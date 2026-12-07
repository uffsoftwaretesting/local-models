# local-models

Os modelos de linguagem do experimento, prontos para rodar localmente com o [llama.cpp](https://github.com/ggml-org/llama.cpp): registro com hashes, versão do llama.cpp fixada e uma ferramenta de linha de comando (`localllm.py`) para instalar, baixar com verificação, servir e testar. Só usa a biblioteca padrão do Python (3.9+).

Os pesos **não** estão neste repositório. Ele guarda o registro (`models.json`), a versão fixada do llama.cpp (`llama.lock.json`) e o código que baixa e confere tudo.

## Modelos

Todos em quantização **Q6_K** (GGUF), em pares da mesma família (um pequeno e um grande), para isolar o efeito do tamanho.

| Nome | Tipo | Parâmetros | Tamanho | Origem |
|---|---|---|---|---|
| `Qwen3-4B` | SLM | 4B | 3,3 GB | [Qwen/Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF) (oficial) |
| `Qwen3-32B` | LLM | 32B | 26,9 GB | [Qwen/Qwen3-32B-GGUF](https://huggingface.co/Qwen/Qwen3-32B-GGUF) (oficial) |
| `gemma-4-E4B` | SLM | E4B (4,5B efetivos) | 7,1 GB | [unsloth/gemma-4-E4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) |
| `gemma-4-31B` | LLM | 31B | 25,2 GB | [unsloth/gemma-4-31B-it-GGUF](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF) |
| `Phi-4-mini` | SLM | 3,8B | 3,2 GB | [unsloth/Phi-4-mini-instruct-GGUF](https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF) |
| `GPT-6.1-Sol` | LLM (API) | não divulgado | — | OpenAI, **só por API** (veja [Modelo remoto](#modelo-remoto-gpt-61-sol)) |

A Qwen publica o GGUF Q6_K oficial. O Google e a Microsoft não publicam GGUF oficial nessa quantização, então os modelos Gemma e Phi vêm do mesmo quantizador de terceiros (unsloth). O SHA-256 de cada arquivo está em `models.json`, e o download só é aceito se o hash conferir.

Os cinco primeiros rodam localmente. O GPT-6.1 Sol é o modelo de referência por API do experimento: não há arquivo para baixar, e a ferramenta o trata como modelo remoto.

## Requisitos

- **Instalador do llama.cpp:** Linux x86_64 com GPU NVIDIA e driver 570 ou mais novo (CUDA 12.8). Em outros sistemas, instale o llama.cpp por conta (ex.: `brew install llama.cpp`) e aponte para ele com `LLAMA_SERVER=/caminho/llama-server`. Sem GPU, use `--cpu` (bem mais lento).
- **Memória de vídeo**, medida na RTX 5090 (32 GB) com contexto de 16k e cache KV f16:

| Modelo | VRAM (16k) |
|---|---|
| Qwen3-32B | 29,9 GB (apertado: nada mais cabe na placa) |
| gemma-4-31B | 27,3 GB |
| Qwen3-4B | ~5 GB |

  O Qwen3-32B não cabe com 32k de contexto no cache f16 (só com cache q8_0, no limite); o Gemma 4 31B aceita até 64k com q8_0. Os modelos menores cabem em placas de 8 a 16 GB.
- **Disco:** ~66 GB para os cinco modelos.

## Uso

```bash
# 1) instala o llama.cpp fixado (b13041), conferindo o SHA-256
python3 localllm.py install-llama

# 2) baixa os modelos (retoma se cair; confere o SHA-256 no fim)
python3 localllm.py download                 # todos
python3 localllm.py download Qwen3-4B        # ou só alguns

# 3) confere o que já está no disco
python3 localllm.py list
python3 localllm.py verify

# 4) teste rápido: sobe, pergunta, mede a velocidade e encerra
python3 localllm.py smoke Qwen3-4B

# 5) servidor com API compatível com OpenAI em http://127.0.0.1:8080/v1
python3 localllm.py serve Qwen3-32B
```

Os modelos e o llama.cpp ficam em `~/.local/share/localllm`. Para mudar, use `--models-dir` e `--llama-dir` (antes do comando) ou as variáveis `LOCALLLM_MODELS` e `LOCALLLM_LLAMA`.

O servidor sobe com `-ngl 99 -c 16384 -np 1 --seed 1` (tudo na GPU, um slot, semente fixa). Ajuste o contexto com `--ctx`.

### Modo de raciocínio (Qwen3)

O Qwen3 raciocina por padrão, o que aumenta tokens e tempo. O registro marca `"chat_template_kwargs": {"enable_thinking": false}` para os modelos Qwen3: envie esse campo **em cada requisição** para desligar o raciocínio.

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Olá!"}],
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

## Modelo remoto (GPT-6.1 Sol)

Ele só existe como serviço da OpenAI, então não há `download`, `verify` nem `serve` para ele. Em vez disso:

1. **Preencha o identificador:** em `models.json`, coloque em `"api_model"` o identificador exato do modelo na API (o texto do campo `model`). Enquanto estiver `null`, a ferramenta avisa em vez de chamar.
2. **Defina a chave por variável de ambiente**, na sua conta: `export OPENAI_API_KEY=...`. Nunca a coloque em arquivos do repositório nem em `/backup`, que todos os usuários das máquinas leem. A chave não é gravada em nenhum registro.
3. **Use:**

```bash
python3 localllm.py list                                    # mostra se api_model e a chave estão ok
python3 localllm.py smoke GPT-6.1-Sol                       # uma chamada de teste, com tokens usados
python3 localllm.py ask GPT-6.1-Sol "sua pergunta" --max-tokens 800 --temperature 0 --seed 1
```

**Registro de cada resposta.** Toda chamada acrescenta uma linha a `~/.local/share/localllm/respostas/GPT-6.1-Sol.jsonl` (ou ao arquivo dado em `--log`) com a resposta bruta, a data, o identificador pedido e o devolvido pela API, o id da requisição, os tokens usados e o corpo enviado (sem a chave). Modelos de API são descontinuados, então guarde esses arquivos junto com os resultados do experimento.

**Ajustes no registro**, se a API recusar algo: `"envia_temperatura": false` e/ou `"envia_seed": false` (alguns modelos de raciocínio não aceitam), `"max_tokens_param": "max_completion_tokens"` (outro nome para o limite de tokens) e `"request_defaults"` para parâmetros fixos extras.

**Limites a conhecer**
- O cliente usa `/chat/completions`. Se o modelo exigir outra API (por exemplo a Responses API), o cliente precisa ser adaptado.
- Modelos de raciocínio gastam o limite de tokens pensando; se a resposta vier vazia com `finish_reason=length`, aumente `--max-tokens`.
- O tempo de uma API inclui rede e a carga dos servidores do provedor, então **não é comparável** aos tempos dos modelos locais. Para custo, use os tokens registrados.
- Sem semente ou temperatura fixas, a resposta pode variar entre execuções.
- O cliente foi testado só contra um servidor local compatível com o protocolo (chave e identificador de teste), e **ainda não contra a API real da OpenAI**.

## Reprodutibilidade

- Versão do llama.cpp fixada em `llama.lock.json` (build `b13041`, commit `56354d960`, de 07/12/2026), com o SHA-256 dos dois pacotes.
- SHA-256 e tamanho exatos de cada modelo em `models.json`.
- O texto gerado pode variar entre GPUs e versões do llama.cpp mesmo com temperatura 0. Para comparar modelos, rode todos na mesma máquina e na mesma versão.

## Licenças

Os pesos não são redistribuídos aqui. Cada modelo tem a sua licença no repositório de origem (links na tabela); leia-a antes de usar.
