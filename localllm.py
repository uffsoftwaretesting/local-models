#!/usr/bin/env python3
"""localllm: instala o llama.cpp fixado, baixa/verifica e roda localmente os modelos do experimento.
Só biblioteca padrão do Python (3.9+). Veja o README.md."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
REG = json.load(open(os.path.join(ROOT, "models.json"), encoding="utf-8"))["models"]
LOCK = json.load(open(os.path.join(ROOT, "llama.lock.json"), encoding="utf-8"))
HOME = os.environ.get("LOCALLLM_HOME", os.path.expanduser("~/.local/share/localllm"))
GB = 1e9


# ---------- caminhos ----------
def models_dir(a):
    return os.path.abspath(a.models_dir or os.environ.get("LOCALLLM_MODELS") or os.path.join(HOME, "models"))


def llama_dir(a):
    return os.path.abspath(a.llama_dir or os.environ.get("LOCALLLM_LLAMA") or os.path.join(HOME, "llama.cpp", LOCK["build"]))


def model_path(a, name):
    m = REG[name]
    return os.path.join(models_dir(a), m["repo"].split("/")[-1], m["file"])


def pick(names):
    if not names:
        return list(REG)
    bad = [n for n in names if n not in REG]
    if bad:
        sys.exit(f"modelo desconhecido: {', '.join(bad)}. Disponíveis: {', '.join(REG)}")
    return names


# ---------- utilidades ----------
def sha256_of(path, label=""):
    """SHA-256 do arquivo. O progresso só aparece em terminal (não polui logs)."""
    h, done, total = hashlib.sha256(), 0, os.path.getsize(path)
    show = bool(label) and total > 2**30 and sys.stdout.isatty()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
            done += len(chunk)
            if show:
                print(f"\r  calculando SHA-256 de {label}: {100 * done // total}%", end="", flush=True)
    if show:
        print("\r" + " " * 70 + "\r", end="")
    return h.hexdigest()


def fetch(url, dest, size, sha256):
    """Download com retomada (.part), conferindo tamanho e SHA-256 no fim."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    tty = sys.stdout.isatty()
    for attempt in range(1, 6):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:  # servidor ignorou o Range: recomeça do zero
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    last = time.time()
                    while chunk := r.read(4 * 1024 * 1024):
                        f.write(chunk)
                        have += len(chunk)
                        if tty and time.time() - last > 5:
                            print(f"\r  {have / GB:6.2f} / {size / GB:.2f} GB", end="", flush=True)
                            last = time.time()
            if tty:
                print("\r" + " " * 40 + "\r", end="")
            if os.path.getsize(part) == size:
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f"\n  tentativa {attempt} falhou ({e}); retomando...")
            time.sleep(5)
    if not os.path.exists(part) or os.path.getsize(part) != size:
        sys.exit(f"download incompleto: {dest}")
    got = sha256_of(part, os.path.basename(dest))
    if got != sha256:
        os.rename(part, dest + ".invalido")
        sys.exit(f"SHA-256 diferente em {os.path.basename(dest)}: esperado {sha256}, obtido {got}")
    os.replace(part, dest)


def is_remote(name):
    return bool(REG[name].get("remoto"))


def status(a, name):
    if is_remote(name):
        return "remoto"
    p, m = model_path(a, name), REG[name]
    if not os.path.exists(p):
        return "ausente"
    return "presente" if os.path.getsize(p) == m["size_bytes"] else "tamanho incorreto"


# ---------- comandos ----------
def cmd_list(a):
    print(f"modelos em: {models_dir(a)}\nllama.cpp {LOCK['build']} em: {llama_dir(a)}\n")
    print(f"{'nome':13s} {'tipo':9s} {'parâmetros':20s} {'tamanho':>8s}  estado")
    for n, m in REG.items():
        if is_remote(n):
            estado = "remoto"
            estado += "; api_model " + ("ok" if m.get("api_model") else "A PREENCHER")
            estado += "; chave " + ("ok" if os.environ.get(m["api_key_env"]) else f"ausente ({m['api_key_env']})")
            print(f"{n:13s} {m['tipo']:9s} {m['parametros']:20s} {'-':>8s}  {estado}")
        else:
            print(f"{n:13s} {m['tipo']:9s} {m['parametros']:20s} {m['size_bytes'] / GB:6.1f}GB  {status(a, n)}")


def cmd_install_llama(a):
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        sys.exit("O instalador só cobre Linux x86_64 com CUDA 12.8. Em outros sistemas instale o llama.cpp por conta "
                 "(ex.: brew install llama.cpp) e aponte para ele com a variável LLAMA_SERVER.")
    dest = llama_dir(a)
    os.makedirs(dest, exist_ok=True)
    for asset in LOCK["assets"]:
        tgz = os.path.join(dest, asset["name"])
        print(f"baixando {asset['name']} ({asset['size_bytes'] / 1e6:.0f} MB)")
        fetch(f"{LOCK['base_url']}/{asset['name']}", tgz, asset["size_bytes"], asset["sha256"])
        with tarfile.open(tgz) as t:
            t.extractall(dest, filter="data")
        os.remove(tgz)
    exe, _ = server_bin(a)
    print(f"ok: {exe}")


def cmd_download(a):
    for n in pick(a.models):
        if is_remote(n):
            print(f"{n}: modelo remoto (API), nada a baixar")
            continue
        m, p = REG[n], model_path(a, n)
        if status(a, n) == "presente" and not a.verify:
            print(f"{n}: já presente (use --verify para conferir o SHA-256)")
            continue
        if status(a, n) == "presente" and a.verify:
            ok = sha256_of(p, n) == m["sha256"]
            print(f"{n}: {'SHA-256 confere' if ok else 'SHA-256 DIFERENTE, apague o arquivo e baixe de novo'}")
            continue
        print(f"{n}: baixando {m['size_bytes'] / GB:.1f} GB de {m['repo']}")
        fetch(f"https://huggingface.co/{m['repo']}/resolve/main/{m['file']}", p, m["size_bytes"], m["sha256"])
        print(f"{n}: ok, SHA-256 conferido")


def cmd_verify(a):
    bad = 0
    for n in pick(a.models):
        if is_remote(n):
            print(f"{n}: modelo remoto (API), sem arquivo para verificar")
            continue
        if status(a, n) != "presente":
            print(f"{n}: {status(a, n)}")
            bad += 1
            continue
        ok = sha256_of(model_path(a, n), n) == REG[n]["sha256"]
        print(f"{n}: {'SHA-256 confere' if ok else 'SHA-256 DIFERENTE'}")
        bad += not ok
    sys.exit(1 if bad else 0)


def server_bin(a):
    """(executável, ambiente). LLAMA_SERVER sobrepõe o binário fixado."""
    env = dict(os.environ)
    if os.environ.get("LLAMA_SERVER"):
        return os.environ["LLAMA_SERVER"], env
    b, d = LOCK["build"], llama_dir(a)
    cuda = os.path.join(d, f"cudart-llama-{b}-bin-ubuntu-cuda-12.8-x64")
    main = os.path.join(d, f"llama-{b}")
    env["LD_LIBRARY_PATH"] = ":".join(p for p in (cuda, main, env.get("LD_LIBRARY_PATH", "")) if p)
    exe = os.path.join(main, "llama-server")
    if not os.path.exists(exe):
        sys.exit(f"llama-server não encontrado em {exe}. Rode: python3 localllm.py install-llama")
    return exe, env


def server_args(a, name, port):
    p = model_path(a, name)
    if status(a, name) != "presente":
        sys.exit(f"{name} não está em {p}. Rode: python3 localllm.py download {name}")
    args = ["-m", p, "-ngl", "0" if a.cpu else "99", "-c", str(a.ctx), "-np", "1", "--seed", "1",
            "--host", a.host, "--port", str(port), "--no-webui"]
    return args


def cmd_serve(a):
    if is_remote(a.model):
        sys.exit(f"{a.model} é um modelo remoto (API): não há servidor local para subir. Use: python3 localllm.py ask {a.model} \"pergunta\"")
    exe, env = server_bin(a)
    args = [exe] + server_args(a, a.model, a.port)
    print("servidor OpenAI-compatível em", f"http://{a.host}:{a.port}/v1 (Ctrl+C para parar)")
    os.execvpe(exe, args, env)


def _post(port, path, body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def cmd_smoke(a):
    if is_remote(a.model):
        raw, rec = remote_chat(a.model, [{"role": "user", "content": "Write a one-line Python function that returns the square of x."}],
                               a, max_tokens=120, temperature=0, seed=1)
        print(f"{a.model}: respondeu em {rec['tempo_s']}s | modelo devolvido pela API: {rec['modelo_devolvido']}")
        print("resposta:", _texto(raw)[:200])
        print(f"tokens: {rec['uso']} | registro em: {rec['_arquivo']}")
        return
    exe, env = server_bin(a)
    port = a.port
    proc = subprocess.Popen([exe] + server_args(a, a.model, port), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                sys.exit("o llama-server encerrou ao subir (veja memória disponível / --cpu)")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3)
                break
            except Exception:
                if time.time() - t0 > 900:
                    sys.exit("tempo esgotado esperando o servidor")
                time.sleep(2)
        body = {"messages": [{"role": "user", "content": "Write a one-line Python function that returns the square of x."}],
                "temperature": 0, "max_tokens": 120, "seed": 1}
        if REG[a.model]["chat_template_kwargs"]:
            body["chat_template_kwargs"] = REG[a.model]["chat_template_kwargs"]
        d = _post(port, "/v1/chat/completions", body)
        tm = d.get("timings", {})
        vram = ""
        if shutil.which("nvidia-smi"):
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True)
            vram = f" | VRAM em uso: {out.stdout.strip()}"
        print(f"{a.model}: carregou em {time.time() - t0:.0f}s{vram}")
        print("resposta:", d["choices"][0]["message"]["content"].strip()[:200])
        print(f"prompt: {tm.get('prompt_per_second', 0):.0f} tok/s | geração: {tm.get('predicted_per_second', 0):.1f} tok/s")
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()


# ---------- modelos remotos (API compatível com OpenAI) ----------
def remote_cfg(name):
    m = REG[name]
    if not m.get("api_model"):
        sys.exit(f"{name}: preencha \"api_model\" em models.json com o identificador exato do modelo na API.")
    key = os.environ.get(m["api_key_env"])
    if not key:
        sys.exit(f"{name}: defina a chave na variável {m['api_key_env']} (export {m['api_key_env']}=...). "
                 "Não a coloque em arquivos do repositório nem em /backup (legível por todos).")
    base = os.environ.get("LOCALLLM_API_BASE_URL") or m["base_url"]  # a variável permite testar contra um servidor local
    return m, key, base.rstrip("/")


def remote_chat(name, messages, a, max_tokens=512, temperature=None, seed=None):
    """Uma chamada à API. Grava a resposta bruta e os metadados em <HOME>/respostas/<modelo>.jsonl
    (nunca a chave). Devolve (resposta bruta, registro)."""
    m, key, base = remote_cfg(name)
    body = {"model": m["api_model"], "messages": messages, **m.get("request_defaults", {})}
    body[m.get("max_tokens_param", "max_tokens")] = max_tokens
    if m.get("envia_temperatura", True) and temperature is not None:
        body["temperature"] = temperature
    if m.get("envia_seed", True) and seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            raw, rid = json.loads(r.read()), r.headers.get("x-request-id")
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", "replace")[:500].replace(key, "***")
        sys.exit(f"{name}: erro HTTP {e.code}: {msg}")
    except urllib.error.URLError as e:
        sys.exit(f"{name}: falha de rede: {e.reason}")
    path = os.path.abspath(getattr(a, "log", None) or os.path.join(HOME, "respostas", f"{name}.jsonl"))
    rec = {"quando": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "modelo": name, "api_model_pedido": m["api_model"],
           "modelo_devolvido": raw.get("model"), "request_id": rid, "tempo_s": round(time.time() - t0, 2),
           "uso": raw.get("usage"), "requisicao": body, "resposta": raw}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    rec["_arquivo"] = path
    return raw, rec


def _texto(raw):
    """Texto da resposta. Se vier vazio, avisa o motivo provável (modelos de raciocínio gastam o limite pensando)."""
    ch = raw["choices"][0]
    txt = (ch["message"].get("content") or "").strip()
    if not txt:
        return (f"[resposta vazia; finish_reason={ch.get('finish_reason')}. Se for 'length', o limite de tokens acabou "
                "antes da resposta (tokens de raciocínio contam): aumente --max-tokens]")
    return txt


def cmd_ask(a):
    raw, rec = remote_chat(a.model, [{"role": "user", "content": a.prompt}], a, a.max_tokens, a.temperature, a.seed)
    print(_texto(raw))
    print(f"\n[tokens: {rec['uso']} | modelo devolvido: {rec['modelo_devolvido']} | registro: {rec['_arquivo']}]", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models-dir", help="onde ficam os GGUF (padrão: $LOCALLLM_MODELS ou ~/.local/share/localllm/models)")
    ap.add_argument("--llama-dir", help="onde fica o llama.cpp (padrão: $LOCALLLM_LLAMA ou ~/.local/share/localllm/llama.cpp/<build>)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="mostra os modelos e se estão presentes").set_defaults(f=cmd_list)
    sub.add_parser("install-llama", help="baixa e confere o llama.cpp fixado").set_defaults(f=cmd_install_llama)
    p = sub.add_parser("download", help="baixa os modelos (retoma se cair) e confere o SHA-256")
    p.add_argument("models", nargs="*"); p.add_argument("--verify", action="store_true", help="confere o SHA-256 dos já presentes")
    p.set_defaults(f=cmd_download)
    p = sub.add_parser("verify", help="confere o SHA-256 dos modelos presentes")
    p.add_argument("models", nargs="*"); p.set_defaults(f=cmd_verify)
    for nome, f, ajuda in (("serve", cmd_serve, "sobe o servidor (API compatível com OpenAI)"),
                           ("smoke", cmd_smoke, "sobe, faz uma pergunta, mede velocidade e encerra")):
        p = sub.add_parser(nome, help=ajuda)
        p.add_argument("model", choices=list(REG))
        p.add_argument("--ctx", type=int, default=16384)
        p.add_argument("--port", type=int, default=8080 if nome == "serve" else 18080)
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--cpu", action="store_true", help="sem GPU (muito mais lento)")
        p.add_argument("--log", help="(só modelos remotos) arquivo .jsonl onde gravar as respostas")
        p.set_defaults(f=f)
    p = sub.add_parser("ask", help="faz uma pergunta a um modelo remoto (API) e grava a resposta bruta")
    p.add_argument("model", choices=[n for n in REG if is_remote(n)])
    p.add_argument("prompt")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--log", help="arquivo .jsonl onde gravar as respostas (padrão: <home>/respostas/<modelo>.jsonl)")
    p.set_defaults(f=cmd_ask)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
