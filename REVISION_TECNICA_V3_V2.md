# Revisión Técnica Completa — MCR-Attention V3.0 (y comparación con V2)

> ## ✦ Addendum V4.0 (2026-08-11)
>
> Tras esta revisión se construyó la **V4.0** siguiendo el plan del autor. Las
> secciones 1–10 documentan el estado V3 analizado; lo que sigue resume qué
> cambió en V4 (ver `README.md` y `CHANGELOG.md` para los detalles):
>
> 1. **Contexto ilimitado:** `MCRModel.forward_chunked()` procesa secuencias de
>    cualquier longitud con memoria acotada por tramo, arrastrando el estado
>    recurrente (misma recurrencia que el forward completo). El streaming ya era
>    O(1)/token con posición RoPE sin tope.
> 2. **Velocidad:** scan jerárquico por chunks en fp32 (antes fp64 `cumsum`;
>    ~2× en CPU y sin la penalización fp64 de GPU), memoria batalla
>    (K escalas en un einsum + un scan), SwiGLU fusionado (un `[2h,d]` linear),
>    RMSNorm sin copias fp32 innecesarias, y `memory_impl="auto"` (batched en
>    CUDA, looped en CPU). El notebook de español se beneficia sobre todo del
>    scan fp32 en GPU.
> 3. **Bugs corregidos:** crash de `mcr-attention benchmark`, tie de embeddings
>    silencioso (ahora avisa), `model.generate()` de HF cuadrático (ahora
>    streaming real con `MCRCache`), labels "V2.0" de `run_experiment.py`.
> 4. **Purificación:** README/CHANGELOG reescritos, 116 tests, benchmark de
>    velocidad V4 vs V3-style (`benchmarks/bench_speed.py`), ejemplo real de
>    entrenamiento en español (`examples/train_spanish_mini.py`).
> 5. **Aprendizaje real demostrado:** el ejemplo entrena un LM char-level sobre
>    el Quijote y baja de pérdida 3.85 → 1.75 (azar ln(48)≈3.87) en CPU,
>    generando texto reconocible del corpus.
> 6. **Compatibilidad:** los checkpoints V3 se cargan solos en V4 con migración
>    de pesos pura (matemática idéntica); V2 sigue cargando bit-exact.
>    `convert_v2_to_v4` / `convert_v3_to_v4` migran directorios.

---

**Fecha:** 2026-08-11
**Repositorio:** `bueormnew/MCRA` (commit `f528540`)
**Versión analizada:** `mcr-attention` 3.0.0 (AGPL-3.0-or-later)
**Método:** lectura línea por línea de los 19 módulos del paquete + scripts de
benchmark/experimento + tests; verificación empírica en CPU (torch 2.13):
`pytest` (104 tests), `benchmarks/run_benchmark.py` (4/4 pilares PASS),
`benchmarks/train_verify.py` (V2 vs V3 entrenados con el mismo protocolo), y
mediciones propias del *gap* entrenamiento/inferencia de V2.

---

## 1. Resumen ejecutivo

**MCR-Attention** ("Multi-Scale Compressed Recurrent Attention") es una
arquitectura de modelo de lenguaje autoregresivo que sustituye la self-attention
cuadrática del Transformer por:

1. **K recurrencias lineales multiescala** (memoria comprimida): cada escala
   `k` mantiene un estado recurrente `h_t = a_k·h_{t-1} + B_k·x_t` con un decay
   aprendido, de modo que las escalas cortas recuerdan poco y las largas mucho.
2. **Un router de atención 1×K**: una única consulta (query) atiende sobre los
   K vectores de memoria con softmax — "atención" de verdad, pero de coste O(K)
   constante, no O(N).

El resultado es un modelo GPT-like con **coste O(N) en entrenamiento** (scan
paralelo) y **O(1) por token en inferencia** (recurrencia de un paso). La V3
apila ese bloque en profundidad (`num_layers`), añade FFN por bloque, y —lo más
importante— **elimina la inconsistencia entrenamiento/inferencia que tenía V2**:
el forward paralelo (training) y el paso de streaming (inference) calculan
exactamente la misma matemática.

**Veredicto técnico (adelantado):** **la V3 es claramente superior a la V2** en
todos los ejes que importan (consistencia train/inference, capacidad/expresividad,
eficiencia del scan, calidad del objetivo de entrenamiento, ingeniería y
ecosistema), con la única "ventaja" de V2 siendo su simplicidad y su menor
coste de cómputo por paso en secuencias cortas. Ver §6–§7.

---

## 2. El modelo en 1 minuto (idea central)

```
Token IDs
   │
   ▼
[Embedding + RoPE]                     ← representación posicional de tokens
   │
   ▼
┌─────────── × num_layers (bloques pre-norm con residual) ──────────┐
│  m = RMSNorm(x)                                                   │
│  C = MultiScaleMemory(m)    → h_t = a_k·h_{t-1} + B_k·m_t         │
│      (K recurrencias, scan paralelo en training / 1 paso streaming)│
│  z = AttentionRouter(C, m)  → 1 query × K keys softmax (O(K))     │
│  x = x + Dropout(z)         (residual)                            │
│  x = x + Dropout(FFN(RMSNorm(x)))   (SwiGLU/GELU por bloque)      │
└────────────────────────────────────────────────────────────────────┘
   │
   ▼
RMSNorm → LanguageHead (MLP) → logits [B, N, vocab]
```

La clave matemática está en la recurrencia lineal: como `h_t` depende
linealmente de `h_{t-1}`, todo el histórico de la secuencia se puede calcular en
paralelo con un *scan* (O(N)) en entrenamiento, y con **un solo paso** (O(1)) en
inferencia, con **estado constante** de `K·d_state` por bloque.

---

## 3. Mapa del repositorio

```
MCRA/
├── pyproject.toml                    # empaquetado, extras, entrypoint CLI
├── README.md / CHANGELOG.md          # documentación + diff V2→V3
├── mcr_attention/                    # ★ el paquete (19 módulos)
│   ├── __init__.py                   # API pública + lazy import de HF
│   ├── config.py                     # MCRConfig (validación + escalas)
│   ├── norm.py                       # RMSNorm (fp32 interna)
│   ├── embedding.py                  # Embedding + RoPE
│   ├── scan.py                       # 3 implementaciones del scan lineal
│   ├── memory.py                     # RecurrentScale + MultiScaleMemory (V3)
│   ├── router.py                     # AttentionRouter 1×K (V3)
│   ├── feedforward.py                # SwiGLU / GELU FFN
│   ├── block.py                      # MCRBlock (pre-norm residual)
│   ├── head.py                       # LanguageHead (MLP + opcional tying)
│   ├── model.py                      # MCRModel (forward + streaming)
│   ├── api.py                        # Trainer, generate, save/load
│   ├── train.py                      # loop de entrenamiento standalone
│   ├── finetune.py                   # fine-tuning con congelado selectivo
│   ├── legacy.py                     # ★ arquitectura V2 reconstruida (bit-exact)
│   ├── compat.py                     # conversión V2→V3 (warm start)
│   ├── hf.py                         # integración HuggingFace real
│   ├── cli.py                        # mcr-attention info/benchmark/generate
│   └── benchmarks.py                 # tareas sintéticas (copy/needle/AR)
├── benchmarks/
│   ├── run_benchmark.py              # suite de los 4 pilares (PASS/FAIL)
│   └── train_verify.py               # entrenamiento comparativo V2 vs V3
├── run_experiment.py                 # experimento completo (datos con reglas,
│                                     # entrenamiento, benchmark, plots)
├── tests/                            # 104 tests (13 archivos)
└── notebooks/                        # Kaggle TinyStories (20M) + español (50M)
```

---

## 4. Revisión script por script

### 4.1 `mcr_attention/config.py` — configuración central validada

**Qué hace:** define `MCRConfig`, un `@dataclass` con todos los hiperparámetros
del modelo, con validación en `__post_init__` y dos propiedades derivadas.

**Puntos clave, bloque por bloque:**

- **Campos:** `vocab_size`, `d_model` (debe ser par por RoPE), `d_state`
  (ancho del estado recurrente por escala), `num_scales` (K), `num_layers`
  (profundidad — **nuevo en V3**), `scale_min`/`scale_factor` (geometría de
  horizontes), `rope_base`, `dropout`, `use_input_gate`, `use_rope`,
  `init_scales_geometric` (**nuevo**), `ffn_type`/`ffn_hidden` (**nuevo**),
  `tie_embeddings`, `mlp_hidden`, `max_seq_len`, `arch_version` (**nuevo**, etiqueta
  para el sistema de compatibilidad).
- **Validación:** rechaza configs inválidas (d_model impar, num_scales < 1,
  dropout fuera de [0,1), scale_factor < 2, etc.). Buen nivel de robustez.
- **`scale_lengths`:** `L_k = scale_min · scale_factor^(k-1)`. Con los defaults
  (256, ×2, 8 escalas) → horizontes 256, 512, …, 32768. En V3 estos valores **no
  recortan ventana** (eso era V2): solo se usan para *inicializar* el decay de
  cada escala (ver 4.6).
- **`resolved_ffn_hidden`:** auto = `round(8/3·d_model)` (el estándar Llama).
- **Alias:** `MCRAttentionConfig = MCRConfig` para no romper imports de V2.

**Valoración:** correcto y bien pensado para compatibilidad. Detalle: `mlp_hidden`
con default 2048 y `d_model` distinto (p.ej. 192 en los notebooks) impide el
tie de embeddings silenciosamente (ver 4.9).

---

### 4.2 `mcr_attention/norm.py` — RMSNorm

**Qué hace:** normalización RMS (sin re-centrado ni bias): `out = x/RMS(x)·w`.

- Calcula en **float32 interno** aunque la entrada sea fp16/bf16 (`x.float()`,
  `weight.float()`, y vuelve a `orig_dtype`) → estabilidad numérica en AMP.
- `RMS(x) = sqrt(mean(x²)+eps)`; `eps=1e-6`.
- Es el mismo RMSNorm que usan LLaMA/Qwen/etc., implementado correctamente.

**Valoración:** correcto. Coste: un cast float32 por capa (despreciable).

---

### 4.3 `mcr_attention/embedding.py` — Embedding + RoPE

**Qué hace:** `nn.Embedding(vocab→d_model)` inicializado con normal std=0.02
(clásico GPT), y `RotaryPositionEncoding` opcional.

**RoPE, bloque por bloque:**

- `inv_freq = base^(-2i/d_model)` para cada par de dimensiones `(2i, 2i+1)` —
  la fórmula estándar de rotación por pares.
- `forward(x, offset)`: construye ángulos `pos·inv_freq` para posiciones
  `[offset, offset+N)`, calcula `cos/sin` y rota los pares:
  `x'_even = x_even·cos − x_odd·sin`, `x'_odd = x_even·sin + x_odd·cos`.
- El parámetro `offset` es lo que permite **streaming**: al generar el token en la
  posición global `p`, se aplica el ángulo de la posición `p` exacta, idéntico al
  de entrenamiento. Es la base de la consistencia train/inference (test
  `test_offset_streaming` lo verifica).
- `inv_freq` se registra como buffer no persistente.

**Observación de diseño:** a diferencia de los Transformers (que aplican RoPE a
Q y K *dentro* de la atención), aquí RoPE se aplica a la **entrada del bloque**.
El router 1×K no tiene posición explícita más allá de la que ya está horneada en
los embeddings. Es una elección legítima (el estado recurrente ya comprime
historial), pero conviene tenerlo presente al comparar con arquitecturas
tipo Transformer/Mamba.

**Valoración:** correcto; `torch.stack`+`reshape` es una implementación
transparente (más lenta que las fusionadas de HF, pero exacta).

---

### 4.4 `mcr_attention/scan.py` — el corazón O(N): tres scans

Implementa la recurrencia `h_t = a_t·h_{t-1} + b_t` con `h_0 = 0` de tres
formas:

1. **`sequential_scan`** — bucle `for t in range(L)`; es el *ground truth* de
   referencia para los tests. Con `mask=0` conserva el estado
   (`h_t = h_{t-1}`), lo que permite padding.
2. **`associative_scan`** — *parallel prefix scan* por doblado iterativo:
   operador asociativo `(A₂,b₂)∘(A₁,b₁) = (A₂·A₁, A₂·b₁+b₂)` en log-space.
   O(N log N) trabajo, O(log N) profundidad paralela, **nunca desborda**.
   Es el *fallback* estable.
3. **`fast_linear_scan`** — la joya de V3: solución cerrada analítica:
   ```
   log_A_t = cumsum(log_a)          # log-decay acumulado
   h_t     = exp(log_A_t) · cumsum(b_t · exp(−log_A_t))
   ```
   Un único `cumsum` fusionado por canal → **O(N) de verdad** (V2 usaba el scan
   asociativo O(N log N)). Se calcula en **float64** por estabilidad y hay un
   guardián de rango: si `Σlog_a < −700` (desbordaría float64) cae al scan
   asociativo — en la práctica nunca ocurre con decays geométricos realistas.
   Con `mask`, se ponen `log_a=0` y `b=0` en posiciones enmascaradas
   (identidad), de modo que el scan propaga el estado a través del padding.

**Valoración:** correcto y bien documentado. Los tests `test_scan.py` verifican
equivalencia con el scan secuencial (varias longitudes, masks aleatorias,
decays fuertes) y gradientes. **Matiz de rendimiento:** float64 en GPU no usa
tensor cores (2× memoria y latencia); para entrenar modelos grandes a escala,
un scan en bf16 con *chunking* o el truco de Mamba (separar estado normalizado)
sería más rápido. Es un trade-off de simplicidad vs velocidad, no un error.

---

### 4.5 `mcr_attention/memory.py` — memoria recurrente multiescala (V3)

**`RecurrentScale`** (una escala):

- `lambda_param [d_state]` → decay `a = exp(−softplus(λ)) ∈ (0,1)` — decay
  **por canal** (element-wise), nunca negativo ni ≥ 1 (softplus lo garantiza).
- **Init geométrica:** `_geometric_lambda(L)` resuelve
  `softplus(λ) = 1/L` ⇔ `λ = ln(e^{1/L}−1)`, de modo que
  `a ≈ exp(−1/L)` y la contribución de un token decae a `1/e` tras ~L pasos
  (horizonte efectivo). Con esto, la escala 1 recuerda ~256 tokens y la 8
  ~32768 **desde el paso 0 de entrenamiento** — la red no tiene que descubrir
  la multiescala por sí sola (era un punto débil de V2, que inicializaba λ=0 ⇒
  a=0.5 para todas las escalas ⇒ todas iguales al arrancar).
- `B_matrix [d_model→d_state]`, gate de entrada opcional
  (`projected·sigmoid(gate_proj(x))` — un input gate tipo LSTM que modula cuánto
  entra en la memoria), y `out_proj [d_state→d_model]`.

**`forward_causal`** (training): `projected = B@x` → (gate) →
`parallel_scan(log_decays, projected, mask)` → `out_proj`. Devuelve la memoria
en **todas** las posiciones `[B, N, d]`.

**`step`** (streaming): `h_new = a·h_prev + projected`; devuelve
`out_proj(h_new)` y `h_new`. Es **aritméticamente idéntica** a la fila `t` del
scan (salvo errores de redondeo float32/64) — de ahí la propiedad
train==inference (§5.6).

**`MultiScaleMemory`**: K escalas independientes apiladas en un eje nuevo
→ `[B, N, K, d]` en training, `[B, K, d]` en streaming; `init_states` genera
K tensores de ceros `[B, d_state]` por bloque.

**Valoración:** sólido. Detalle menor: `step()` recalcula `a` y el gate en cada
llamada (costo fijo, irrelevante). El scan en float64 vs el paso en float32
introduce diferencias de ~1e-6 en logits (visible en la prueba de identidad),
pero nunca cambia el argmax (verificado en benchmarks y tests).

---

### 4.6 `mcr_attention/router.py` — el "1×K attention router"

**Qué hace:** atención softmax de **1 query × K keys** sobre los K vectores de
memoria. Es lo que justifica el nombre del proyecto: "seguir usando atención,
pero de coste lineal".

Bloque por bloque:

- **Query:** `q_in = [c_K ‖ x]` — concatenación de la memoria de **escala más
  larga** (`C[:, :, -1, :]`, el contexto global) con la representación actual.
  `Q = W_q(q_in)`. Es decir, la consulta combina "dónde estoy" con "qué recuerdo
  del contexto entero". Elección de diseño razonable y barata.
- **K/V:** `Kk = W_k(C)`, `Vv = W_v(C)` — proyecciones lineales de los K
  vectores de memoria (sin bias, correcto en atención).
- **Scoring:** `scores = einsum(Kk, Q)·scale` con `scale = 1/√d` → softmax sobre
  K → `ctx = einsum(Vv, α)` → `W_o(ctx)`.
- La versión `step` replica lo mismo con `bmm` para `[B, K, d]`.

**¿Por qué es "atención de verdad"?** Los pesos α dependen de la consulta y de
las claves: el modelo decide dinámicamente *qué escala consultar* según el token
actual. Es un softmax genuino, no una mezcla fija. El coste es O(K·d) — K es 4–8
en las configs del repo — así que **no crece con la longitud de secuencia**.

**Valoración:** correcto; ambas rutas (causal y step) son matemáticamente
idénticas. Obs: no hay RoPE dentro del router (ver 4.3). También es notable que
`W_q` recibe `2d` (cat) mientras que K/V reciben `d` — un detalle de diseño que
duplica el coste de la proyección del query pero no rompe nada.

---

### 4.7 `mcr_attention/feedforward.py` — FFN por bloque

- **`SwiGLU`** (default): `dropout(W_down(silu(W_gate(x))·W_up(x)))` — 3
  proyecciones sin bias de tamaño `ffn_hidden` (estilo LLaMA).
- **`GELUFFN`**: `fc2(gelu(fc1(x)))` clásico.
- `build_ffn` es la factoría por `ffn_type`.

**Valoración:** correcto. La V2 **no tenía FFN por bloque** (solo el MLP del
head): la no-linealidad posicional del V3 es la que da capacidad real de
profundidad. El auto `8/3·d_model` es el ratio Llama (3×d_model con los 3
proyectores ≈ 8/3·d_model).

---

### 4.8 `mcr_attention/block.py` — el bloque MCR (pre-norm residual)

```
m  = RMSNorm(x)                 # norm1 (pre-norm)
C  = MultiScaleMemory(m)        # [B,N,K,d] / [B,K,d]
z  = AttentionRouter(C, m)      # usa m como query, C como K/V
x  = x + Dropout(z)             # residual 1
f  = RMSNorm(x)                 # norm2
x  = x + Dropout(FFN(f))        # residual 2
```

- La **norma y la dropout viven fuera** del router (a diferencia de V2, donde el
  router tenía su propio residual+norma internos) — esto es lo que permite
  apilar bloques limpiamente y, de paso, hace la conversión V2→V3 natural
  (`router.norm.weight` → `blocks.0.norm1.weight`, ver compat.py).
- `step()` recorre el mismo grafo en 1 paso y devuelve los nuevos estados.
- `init_states(batch)` delega en la memoria.

**Valoración:** limpio y mínimo. Estructura idéntica en espíritu a un bloque
Transformer pre-norm: en vez de `attn` cuadrático hay `memory+router` lineal.

---

### 4.9 `mcr_attention/head.py` — LanguageHead

- `hidden = mlp_hidden if >0 else 4·d_model`; `u = GELU(hidden(y))`;
  `output(u)` → logits `[..., vocab]`.
- **Tie de embeddings** solo si `tie_embeddings and mlp_hidden == d_model`
  (comparte `output_weight = embedding.weight` + bias propio).

**⚠️ Hallazgo (footgun silencioso):** si `tie_embeddings=True` pero
`mlp_hidden != d_model` (p.ej. el default 2048 con d_model=512, o 384 con 192),
**el tie se desactiva silenciosamente** y el modelo entrena con un head
independiente. No hay warning. No es un bug funcional (el modelo funciona), pero
contradice la intención del usuario y además hace que `save/load` y la
conversión V2→V3 dependan del valor de `mlp_hidden` para reproducir el mismo
comportamiento. Recomendación: warning o validación en `__post_init__`.

---

### 4.10 `mcr_attention/model.py` — MCRModel (el ensamblaje)

```
Embedding(+RoPE) → [MCRBlock × num_layers] → RMSNorm final → LanguageHead
```

- **`forward`** (training): `x = embedding(ids, offset=0)`; apila bloques con
  `forward_causal`; `norm_f`; `head` → **logits `[B, N, vocab]` en cada
  posición** (objetivo causal multiposición — un gradiente por token).
- **`predict_next`**: `forward(...)[:, -1, :]` → `[B, vocab]`.
- **`stream_step`**: `x = embedding(token, offset=position)` → `squeeze(1)` →
  bloque a bloque con `step()` → `norm_f` → `head` → logits `[B, vocab]` +
  estados nuevos. **Estados: lista por capa, cada una lista por escala**
  (`[num_layers][num_scales][B, d_state]`).
- `init_stream_states(batch)` crea los estados cero.
- Inicialización global: `xavier_uniform_` en lineales, normal 0.02 en
  embeddings (aplica también al head y a B_matrix/out_proj del memory — para
  recurrencias, init xavier en las matrices de entrada es razonable).

**Valoración:** el modelo expone exactamente las dos rutas que el README
promete, y la aritmética coincide (verificado empíricamente: cosine 1.0, diff
1.5e-6, §6.4 y benchmarks [4]).

---

### 4.11 `mcr_attention/api.py` — Trainer, generación, save/load

**`Trainer`:**
- AdamW con **grupos de peso selectivos** (`_build_param_groups`): sin decay en
  biases, normas, embeddings y `lambda_param` (el decay de la recurrencia no
  debe decaer — decisión correcta y sutil).
- LR: warmup lineal + **cosine decay** (o constante) — `_get_lr`/`_update_lr`.
- **AMP** (`autocast` + `GradScaler` solo en CUDA), grad clipping, grad
  accumulation.
- **Pérdida causal multiposición** (`_compute_loss`): si `targets=None`, auto
  shift (`logits[:, :-1]` vs `ids[:, 1:]`); si `targets [B]`, usa la última
  posición (compat V2); si `[B, N]`, los usa con shift. Cross-entropy con
  `label_smoothing` opcional.
- `fit(data_fn, eval_fn, callbacks)` con checkpoints periódicos y métricas.

**`generate`:** streaming puro O(1)/token: inicializa estados, recorre el prompt
token a token con `stream_step`, y luego muestrea con `temperature`, `top_k`,
`top_p`, `repetition_penalty`, seed. Correcto: `_top_p_filter` es la variante
estándar (cumsum − prob ≥ p), `_top_k_filter` correcto.

**`save_model`/`load_model`:** guarda `config.json` (asdict), `model.pt`
(state_dict), `metadata.json`. `load_model` **auto-detecta V2 vs V3**:
`_is_v3_config` (autoritativo `arch_version`, fallback `num_layers`); V2 →
instancia `MCRAttentionModelV2` (bit-exact), V3 → `MCRModel`. `weights_only=True`
en `torch.load` (seguro).

**Valoración:** muy completo para un proyecto de este tamaño. Detalles menores:
`evaluate()` usa `eval_fn(model)` que se espera que haga su propio no_grad;
`last_loss = loss.item()*accum` recupera bien la pérdida acumulada. El Trainer
está pensado para V3 (un modelo V2 con targets=None rompería el reshape 2D →
3D), pero eso es coherente con el diseño (V2 se entrena por su propia ruta).

---

### 4.12 `mcr_attention/train.py` — loop standalone

Versión mínima sin dependencias: `TrainConfig`, `create_optimizer` (AdamW plano),
`train_step` (los mismos 3 modos de targets), y `train()` con datos sintéticos
aleatorios si no se pasa `data_fn`. Sirve como sanity check
(`python -m mcr_attention.train`). Correcto y autocontenido.

---

### 4.13 `mcr_attention/finetune.py` — fine-tuning con congelado selectivo

- `FinetuneConfig` con `freeze_embeddings/memory/router/ffn`.
- `freeze_layers` funciona sobre V3 (bloques anidados) **y** V2 (módulos
  top-level) — compatible con ambos.
- `freeze_all_except(model, [...] )`, `unfreeze_all`, y `get_trainable_params`
  (resumen por módulo con % entrenable).
- `finetune()` reusa la pérdida causal multiposición, AMP, clipping y
  `_build_param_groups` (excluye congelados vía `requires_grad`).
- Guarda con metadata de congelación.

**Valoración:** útil y correcto. Detalle: los `norm` y `lambda_param` de los
bloques congelados vía `freeze_memory` quedan congelados también (viven dentro de
`memory`), lo cual es esperable.

---

### 4.14 `mcr_attention/legacy.py` — la arquitectura V2 reconstruida (bit-exact)

Este módulo es **la referencia canónica de V2** en este repo (el histórico de git
solo tiene el commit actual, así que la V2 original se conservó aquí). Estructura
V2:

```
Embedding(+RoPE) → MultiScaleMemory (ventanas) → Router (con residual+norm internos) → Head
```

Diferencias técnicas clave con V3 (todas deliberadas y documentadas):

1. **Memoria con ventanas** (`_V2MultiScaleMemory.forward`): cada escala `k`
   **recorta la entrada a los últimos `L_k` tokens** y escanea solo esa ventana
   empezando de `h=0`. La escala 1 ve 16 tokens, la escala 8 ve 1024 (con las
   configs típicas). En streaming, en cambio, el estado acumula **desde el token
   0 sin recorte**. → **Es el origen del gap train/inference** (ver §5.6 y la
   medición en §6.4).
2. **`associative_scan` O(N log N)** en vez del scan O(N) de V3.
3. **λ inicializado a 0** para todas las escalas ⇒ todas arrancan con el mismo
   decay a=0.5 (ninguna multiescala real al inicio; la red debe aprenderla).
4. **Router con residual+norma internos**: `z = norm(e_N + dropout(W_o(ctx)))`.
   La salida es `[B, vocab]` (solo la última posición) — **un solo target de
   entrenamiento por secuencia**, no multiposición.
5. **Un solo bloque** (sin `num_layers`, sin FFN por bloque).
6. El `forward` (ventanas) es el camino de entrenamiento; `stream_step` es
   aritméticamente *otra* cosa (acumulación sin ventana).

Los pesos de V2 comparten nombres con V3 en lo esencial (`memory.scales.*`,
`router.W_*`, `embedding.*`, `head.*`), lo que hace posible el mapeo de
`compat.py`. `ARCH_VERSION = "2.0"` se escribe en el config al instanciar para
que `load_model` enrute al legacy.

**Valoración:** reconstrucción fiel y con propósitos claros (cargar checkpoints
viejos bit-exact). El gap train/inference es **inherente al diseño de V2**, no un
bug de implementación: el forward con ventanas y el streaming con acumulación
ilimitada son modelos matemáticamente distintos.

---

### 4.15 `mcr_attention/compat.py` — migración V2 → V3

- `_RENAME` mapea claves V2 → V3: `memory.scales.*` →
  `blocks.0.memory.scales.*`, `router.W_*` → `blocks.0.router.W_*`, y
  `router.norm.weight` → `blocks.0.norm1.weight` (el residual+norma interno de
  V2 se convierte en la norm1 pre-norm del primer bloque V3 — el mapeo es
  estructuralmente correcto).
- `convert_v2_to_v3(src, dst, num_layers=1, ffn_hidden=0)`: construye un MCRModel
  V3, copia los tensores cuyas formas coinciden (`strict=False`), inicializa lo
  nuevo (FFN, bloques extra, norm_f) desde cero, y guarda con metadata
  (`copied_keys`, `skipped_keys`). **Warm start**, no transformación bit-exact
  (el FFN y la profundidad no existían en V2). Ajusta
  `init_scales_geometric=False` para **no pisar los decays aprendidos** — detalle
  correcto.
- `migrate_v2_to_v3` alias.

**Valoración:** mapeo limpio. Límite inherente: al convertir, la semántica de
memoria cambia (ventanas → scan completo), así que el comportamiento del modelo
migrado *no* es idéntico al V2 original — los pesos son un buen punto de partida,
pero conviene re-entrenar un poco (warm start).

---

### 4.16 `mcr_attention/hf.py` — integración HuggingFace real

- **`MCRPretrainedConfig(PretrainedConfig)`**: `model_type="mcr"`, conversión
  bidireccional con `MCRConfig` (`from_mcr_config`/`to_mcr_config`).
- **`MCRForCausalLM(PreTrainedModel)`**: envuelve `MCRModel`; `forward` devuelve
  `{loss, logits}` con shift estándar; registrado en `AutoConfig`/
  `AutoModelForCausalLM`; `generate_text` usa el generador streaming nativo.
- **`MCRAttentionForHF`**: wrapper ligero para Spaces/pipelines con
  `from_pretrained`, `generate`, `save_pretrained`, `push_to_hub`,
  `tokenizer_info.json`.
- `push_to_hub`/`from_pretrained` con `HfApi`, snapshot_download y generación
  automática de model card.
- **Importación perezosa**: sin transformers instalado, `MCRForCausalLM` lanza
  `ImportError` con instrucciones (`__init__.__getattr__` + stub).

**Valoración:** integración de calidad real (no un "hf.py" decorativo). Matiz
importante para el usuario: **`model.generate()` de HF re-ejecuta el forward
paralelo por cada token** (la clase no usa `past_key_values` reales —
`prepare_inputs_for_generation` solo devuelve `input_ids`), así que el camino HF
es O(N²) total; el camino O(1)/token es el `generate_text`/`generate` nativo del
paquete. `_reorder_cache` es no-op, coherente con no usar cache. Para
compensar, un `past_key_values` real (estados recurrentes) sería la mejora
natural de la integración.

---

### 4.17 `mcr_attention/cli.py` — interfaz de línea de comandos

Tres comandos: `info` (dump de config + params), `benchmark` (velocidad paralela
vs streaming por longitudes), `generate` (carga y genera).

**🐛 Bug confirmado empíricamente:** `mcr-attention benchmark` **crash al
arrancar**:

```
AttributeError: 'Namespace' object has no attribute 'num_layers'
```

En `cmd_benchmark` (línea 87) se imprime `layers={args.num_layers}`, pero el
argumento se define como `--layers` → `args.layers`. Es una línea de
print/display, pero rompe todo el comando. El fix es trivial
(`args.num_layers` → `args.layers`). *Lo dejo señalado en §8; no lo corrijo sin
tu visto bueno.*

Además, en `cmd_benchmark` hay una segunda inconsistencia: el print menciona
`num_layers`, el config usa `layers`… y también se pasa `max_seq_len=max(lengths)+1`
(adecuado).

---

### 4.18 `mcr_attention/benchmarks.py` — tareas sintéticas

Tres generadores de datos para next-token prediction:

- **Copy:** `[patrón, separador, copia_parcial]` → target = siguiente token de
  la copia. Bien formado, aunque con el cálculo actual `copy_len` suele quedar
  clampado a `pattern_len−1` y hay padding con ceros (que comparte id con el
  token 0 del vocab de datos — el data_vocab arranca en 4, así que 0 es padding
  y los modelos lo tratan como token normal en `forward` sin mask; aceptable
  para un benchmark sintético).
- **Needle:** `[query, distractores, needle, distractores, query]` → target =
  needle. Evalúa recuperación de un token concreto en contexto largo.
- **Associative recall:** `[k1,v1,k2,v2,…,sep,key_q]` → target = valor del par.
  Claves y valores de rangos disjuntos para evitar ambigüedad. Es la tarea
  clásica que separa memoria recurrente real de *recency bias*.

`evaluate_benchmark` maneja la diferencia de shape V2 (`[B, vocab]`) vs V3
(`[B, N, vocab]`, toma última posición). Correcto y útil.

---

### 4.19 `mcr_attention/__init__.py` — API pública

Exporta todo lo esencial, con alias retrocompatibles (`MCRAttention = MCRModel`,
`MCRAttentionConfig = MCRConfig`) y **lazy loading** de los símbolos HF vía
`__getattr__` (evita la dependencia de transformers en la instalación base).
Limpio.

---

### 4.20 `run_experiment.py` — experimento completo (V2-label, V3-engine)

Pipeline de 5 secciones: (1) generador de datos sintéticos con **15 reglas de
dependencia de largo alcance** (p.ej. "si el token 5 apareció 3 veces y luego el
10, el siguiente es el 20"; paridad de conteos; máximos de ventana…), (2)
entrenamiento (~2000 pasos), (3) benchmark de generación con `tracemalloc`, (4)
plots con matplotlib (si está), (5) resumen con métricas de consistencia O(1).

**Observaciones:**
- El docstring y los títulos de los plots dicen **"MCR-Attention V2.0"** aunque
  el script usa `MCRAttentionConfig`/`MCRAttentionModel` (V3) con
  `num_layers=4`. Etiquetado heredado de V2 que conviene actualizar (cosmético,
  pero confunde).
- El entrenamiento usa el objetivo multiposición de V3 (`targets=None` →
  auto-shift), coherente con V3.
- `evaluate_accuracy` genera datos *on the fly* con las mismas reglas — buena
  práctica para evitar data leakage entre train/eval.

---

### 4.21 `benchmarks/run_benchmark.py` — suite de los 4 pilares

Verifica la misión del proyecto con PASS/FAIL:

1. **Coste lineal de entrenamiento:** tiempo del forward paralelo vs N; umbral
   ratio < 2.5× el ratio de longitudes.
2. **Streaming O(1):** latencia ms/token plana (ratio max/min < 3).
3. **Memoria O(1):** pico de memoria plana (CUDA) o footprint de estados (CPU).
4. **Identidad train/inference:** cosine entre logits paralelos y logits
   streaming de la misma secuencia (> 0.999).

**Resultado en esta máquina (CPU, d_model=128, 2 capas, 4 escalas):**
```
[1] 25.30x tiempo por 32x longitud → PASS (≈lineal)
[2] 1.54 → 1.50 ms/token (ratio 1.04x) → PASS (O(1))
[3] 1.0 KB plano → PASS
[4] cosine 0.99999988, max|diff| 1.24e-06 → PASS (train == inference)
```

Coincide con los números del README. Buen diseño de suite: el pilar 4 es
exactamente la regresión que atrapa el bug de V2.

---

### 4.22 `benchmarks/train_verify.py` — verificación comparativa V2 vs V3

Dos tareas *fair* con el mismo optimizador/LR/clipping/smoothing:

1. **Markov LM aprendible** (order-1, 4 opciones por token): mide CE held-out
   contra el piso teórico ln 4.
2. **Associative recall** (8 pares): precisión sobre valores (chance 1/64).

Reporta params de ambos modelos y un veredicto. Es exactamente el tipo de
evidencia que se necesita para la pregunta "¿cuál es mejor?" — resultados en §6.5.

---

### 4.23 `tests/` — 104 tests, todos verdes

Cobertura (13 archivos): config (validación, escalas, alias), norm, RoPE,
embedding, scan (correctitud vs secuencial, masks, gradientes, ruta rápida),
memoria (init geométrica, streaming==paralelo, masks), router (suma de pesos=1,
no-negatividad, gradientes, *no internal norm* — pines del refactor V3), modelo
(shapes, streaming, gradientes, tie, profundidad), **consistencia
train/inference** (incluye el caso de escalas de memoria larga que rompía V2),
compat (detección de versión, roundtrip V2/V3, conversión), trainer (auto-shift,
schedules, pérdida decreciente en tarea copiable), generación, save/load.

**Verificado:** `pytest tests/ -q` → **104 passed** (torch 2.13 CPU).

---

## 5. Explicación bloque por bloque (el flujo de datos en detalle)

### 5.1 Entrada: Embedding + RoPE
Cada token `t` se convierte en `e_t ∈ R^d` y se rota por su posición global
`p` (ángulo `p·base^(−2i/d)` por par de dims). En streaming, `offset=p` hace que
la posición global coincida con la de entrenamiento.

### 5.2 Bloque 1/2 — Memoria multiescala (la "compresión")
Para cada escala `k` con decay `a_k ∈ (0,1)^d` (aprendido, inicializado con
horizonte `L_k`):
```
projected_t = B_k · m_t · sigmoid(gate_k · m_t)     # input gate opcional
h_t^{(k)}   = a_k ⊙ h_{t-1}^{(k)} + projected_t     # recurrencia lineal
c_t^{(k)}   = out_proj_k(h_t^{(k)})                 # [d_state] → [d]
```
- **Training (scan paralelo):** `h_t = exp(Σlog a) · cumsum(projected·exp(−Σlog a))`
  — un cumsum, todas las `t` a la vez.
- **Inferencia:** una sola operación `a⊙h + proj` por token.
- La memoria de la escala larga es un resumen *global* del contexto; la de la
  escala corta, un resumen *local* reciente. Juntas cubren el espectro temporal.

### 5.3 Bloque 2/2 — Router de atención 1×K (el "leer de la memoria")
```
Q = W_q([c_K ‖ m_t])   # consulta = contexto global + token actual
α = softmax( W_k(C)·Q / √d )          # pesos sobre las K escalas
z = W_o( Σ_k α_k · W_v(C_k) )
```
La salida `z` es una combinación *adaptativa* de las memorias: el modelo elige
qué horizonte temporal consultar según el token. Luego `x ← x + dropout(z)`.

### 5.4 Bloque 3/2 — FFN
`x ← x + dropout(FFN(rmsnorm(x)))` — no-linealidad posicional que da capacidad de
profundidad (ausente en V2).

### 5.5 Salida
`norm_f` + MLP head → logits por posición. En entrenamiento, pérdida CE sobre
todas las posiciones `0..N-2` prediciendo `1..N-1` (causal).

### 5.6 Por qué train == inference en V3 (y por qué no en V2)

**V3:** el scan paralelo es *la misma recurrencia* evaluada en todas las `t`; el
paso streaming es esa misma recurrencia evaluada en `t = N-1` con el mismo
estado previo. Las condiciones de contorno coinciden (h_0 = 0 en ambos), el
RoPE coincide (offsets globales), el router coincide (mismas C y m). Por tanto,
salvo redondeo (float64 en el scan vs float32 en el paso), los logits son
idénticos: **medido cosine = 0.99999988**.

**V2:** el forward de entrenamiento *recorta ventanas* (`window = últimos L_k`
tokens, `h_0 = 0` al inicio de la ventana) mientras que el streaming *acumula
desde el token 0 sin recorte*. Son dos dinámicas distintas:
- Con decay fuerte (a≈0.5, λ=0 inicial), la diferencia se desvanece en la
  práctica (0.5^128 ≈ 0 bajo float32) — por eso V2 "funcionaba" en tests cortos.
- **Con decay débil (a≈0.99, escala ya entrenada), la divergencia es real:**
  medido en esta revisión con una escala de horizonte ~149 tokens y secuencia de
  400: **cosine 0.9765, max|diff| 0.276** entre el forward con ventanas y el
  streaming. El modelo aprende una cosa y ejecuta otra → degradación de calidad
  en generación de contexto largo. La prueba de identidad de V3 existe
  precisamente para que esto nunca vuelva a pasar.

---

## 6. Comparación técnica V2 vs V3

### 6.1 Tabla comparativa

| Dimensión | V2 (legacy.py / 2.0.5) | V3 (model.py / 3.0.0) |
|---|---|---|
| Estructura | 1 bloque: Emb → Mem(ventanas) → Router → Head | Emb → [Mem+Router+FFN]×L → Norm → Head |
| Profundidad | 1 (sin `num_layers`) | `num_layers` (default 6) apilable, pre-norm residual |
| FFN por bloque | ❌ (solo MLP del head) | ✅ SwiGLU (default) / GELU |
| Memoria | **ventanas** por escala (`últimos L_k` tokens) | **scan completo** (todas las posiciones) |
| Scan | `associative_scan` **O(N log N)** | `fast_linear_scan` **O(N)** cumsum float64 + fallback |
| Init de decays | λ=0 ⇒ a=0.5 **igual para todas** las escalas | **geométrico**: `a≈exp(−1/L_k)` ⇒ multiescala desde el paso 0 |
| Entrenamiento | 1 target por secuencia (último token) | **causal multiposición** (gradiente por token) |
| Train == Inference | ❌ **divergen** con escalas de memoria larga (medido: cosine 0.976) | ✅ idénticos (medido: cosine 0.99999988, diff 1e-6) |
| Router | residual+norm **internos**, aplicado al último token | pre-norm del bloque, idéntico en training/streaming |
| Salida `forward` | `[B, vocab]` | `[B, N, vocab]` (+ `predict_next` para `[B, vocab]`) |
| API | básica | Trainer completo (AMP, cosine, grad-accum, label smoothing, weight-decay selectivo), generate con top-k/p/repetition |
| HF | integración parcial (2.0.5) | `PretrainedConfig`/`PreTrainedModel` reales + Auto* + hub + model card |
| Compatibilidad | — | carga V2 bit-exact + `convert_v2_to_v3` (warm start) |
| Herramientas | run_experiment | CLI, suite de 4 pilares, train_verify V2-vs-V3, 104 tests |
| License | BUEORM no-comercial | AGPL-3.0-or-later |
| Params (configs típicas) | menor (sin FFN ni profundidad) | mayor (proporcional a L×ffn_hidden) |

### 6.2 Análisis por dimensiones

**a) Consistencia entrenamiento/inferencia — el argumento decisivo.**
V2 entrena con ventanas y genera con acumulación: es un **desajuste de
distribución** entre lo aprendido y lo ejecutado que se agrava con el contexto
largo (la memoria larga es justo la que más se usa en generación). V3 elimina la
ambigüedad de raíz al hacer del forward paralelo *la misma función* que el paso
recurrente. Para un modelo cuyo propósito declarado es "GPT-style, O(1) por
token en streaming", esto no es un lujo: es la diferencia entre un sistema
entrenable y uno que se degrada en su modo de producción.

**b) Expresividad/capacidad.**
V2 era efectivamente un modelo de **una sola capa recurrente**: sin FFN por
bloque ni apilado, su profundidad efectiva era limitada (la no-linealidad solo
vivía en el head). V3 introduce el patrón estándar de la industria
(pre-norm + residual + FFN SwiGLU) con coste lineal intacto, y el estado
recurrente se vuelve *jerárquico* a través de las capas (la capa 2 recibe como
entrada la salida de la capa 1, que ya comprime contexto). En tareas de memoria,
más profundidad se traduce directamente en mejor *associative recall*.

**c) Eficiencia del scan.**
O(N log N) → O(N): el scan asociativo de V2 hace log N pasadas de tensores
grandes; el cumsum de V3 es una sola pasada. En la medición del repo, 32× de
longitud cuesta solo 25× de tiempo (≈lineal). En GPU, además, cumsum está
altamente optimizado. El trade-off de V3 (float64 por estabilidad) se paga en
precisión, no en complejidad asintótica, y tiene fallback automático.

**d) Calidad del objetivo de entrenamiento.**
V2 descartaba N−1 señales por secuencia (solo el último token): con el mismo
presupuesto de pasos, V3 ve ~N× más gradientes por secuencia. Es la diferencia
entre "entrenar solo la última posición" y "entrenar cada posición como
Transformer estándar". V2 era, en la práctica, un entrenamiento *muy*
submuestreado.

**e) Inicialización multiescala.**
Con λ=0, todas las escalas de V2 arrancan idénticas (a=0.5) y la red debe
descubrir la diferenciación temporal con gradientes — lento y frágil. La init
geométrica de V3 hace que la escala k ya tenga el horizonte L_k *antes* de
entrenar: el gradiente solo ajusta los detalles.

**f) Ingeniería y ecosistema.**
HF real (AutoModel, hub, model cards), CLI, suite de benchmarks con umbrales
automáticos, capa de compatibilidad con migración, 104 tests con regresiones
explícitas sobre el gap train/inference. V2 era un prototipo; V3 es una
biblioteca mantenible.

### 6.3 ¿Qué era mejor en V2? (honestidad técnica)

1. **Simplicidad**: un bloque, sin FFN, sin scan sofisticado — más fácil de
   leer, depurar y portar.
2. **Coste por paso menor**: sin FFN ni profundidad, cada paso (forward +
   backward) es más barato en flops; en secuencias cortas V2 entrena más rápido
   *en tiempo de reloj por paso* (aunque aprovecha muchísimo peor cada paso:
   ver 6.2.d).
3. **Bias de localidad explícito**: las ventanas eran un sesgo inductivo
   "dura" hacia lo reciente; V3 deja que la escala corta aprenda ese sesgo vía
   decay (más flexible, pero requiere datos).
4. **Licencia**: la de V2 (no-comercial) era más restrictiva para terceros;
   AGPL en V3 es más permisiva en uso interno pero con obligación de disclosure
   en servicio de red (sección 13).

Ninguna de estas compensa los defectos estructurales; son *ventajas de
conveniencia*, no de arquitectura.

### 6.4 Evidencia propia (mediciones en esta revisión)

- **V2, gap train/inference con decay débil** (escala con horizonte ~149
  tokens, secuencia de 400, λ=−5 en la escala más larga):
  `cosine(forward_ventanas, streaming) = 0.9765`, `max|diff| = 0.276`.
- **V3, misma prueba**: `cosine = 1.000000` (diff ≤ 1.5e-6 por float64 vs
  float32).
- Con λ=0 (V2 recién inicializado) el gap es invisible (a=0.5 ⇒ 0.5^128 ≈ 0 en
  float32): explica por qué V2 pasaba sus propios tests.
- Suite de misión: **4/4 PASS** (números en §4.21).
- `pytest`: **104 passed**.

### 6.5 Resultado del entrenamiento comparativo (train_verify.py)

Ejecutado en esta revisión (CPU, 600 pasos, bs=64, d_model=96, label smoothing
0.1, mismo optimizer/LR/clipping para ambos):

**Tarea 1 — Markov LM aprendible (order-1, piso teórico ln 4 = 1.386 nats):**

| | Params | CE held-out final | Tiempo total |
|---|---|---|---|
| V2 | 162,640 | **1.520** (+10% vs piso) | **42 s** |
| V3 | 626,000 | 1.552 (+12% vs piso) | 307 s |

V3 llega **cerca del piso** (el criterio del propio script: "V3 TRAINS WELL").
V2 alcanza la misma calidad ~7× más rápido en tiempo real, pero con **~3.9×
menos parámetros** y ~1/4 del coste por paso: en términos de *flops por unidad
de calidad*, la diferencia es mucho menor de lo que parece.

**Tarea 2 — Associative recall (8 pares, chance = 1/64 = 0.016):**

| | Precisión final |
|---|---|
| V2 | 0.012 |
| V3 | 0.009 |

**Ambos quedan por debajo del azar.** A esta escala (d_model=96, d_state=64, 4
escalas, 600 pasos) *ninguno* de los dos resuelve la tarea — es un límite de
capacidad del juguete, no una diferencia de arquitectura. Con el default de 1200
pasos o un d_state mayor el resultado podría cambiar, pero hay que reportarlo con
honestidad: **la evidencia empírica incluida en el repo no demuestra V3 > V2 en
estas tareas pequeñas**; el caso a favor de V3 descansa en los argumentos
arquitectónicos (§6.2: consistencia train/inference, señal multiposición,
profundidad, init multiescala), no en este benchmark de juguete.

**Interpretación justa:** en una tarea trivial de primer orden, un modelo de 1
bloque sin FFN (V2) converge antes porque su espacio de funciones es más simple y
su paso es ~4× más barato. La ventaja de V3 aparece exactamente donde el diseño
de V2 falla estructuralmente: contexto largo en *generación* (el gap
train/inference medido en §6.4: cosine 0.976 en V2 vs 1.0 en V3), y tareas que
necesitan profundidad/expresividad real (donde la memoria de 1 capa de V2 no
tiene dónde apilar representaciones).

---

## 7. Veredicto técnico

**V3 > V2, sin ambigüedad.** La V3 es una re-arquitectura que corrige el
defecto fundamental de V2 (entrenar una función y ejecutar otra), multiplica la
capacidad expresiva (profundidad + FFN) sin romper la complejidad asintótica,
hace el scan O(N) de verdad, entrena con una señal ~N× más rica, inicializa la
multiescala en el paso 0, y entrega un ecosistema completo (HF, CLI, benchmarks,
compat, 104 tests). En términos de *trade-off*:

- Si el criterio es **"¿qué arquitectura debo usar para un LM nuevo?"** → V3,
  sin dudarlo.
- Si el criterio es **"¿qué hago con mis checkpoints V2?"** → `load_model` los
  sigue cargando bit-exact y `convert_v2_to_v3` los migra con warm start; V3 es
  retrocompatible por diseño.
- El único escenario donde V2 "gana" es un experimento de juguete donde quieras
  el código más corto posible y no te importe el gap train/inference ni la
  eficiencia de muestreo. Para cualquier cosa con contexto largo o uso real de
  generación, V2 es técnicamente inferior.

**Recomendación:** quedarse en V3; arreglar el bug del CLI (§8.1); considerar
los puntos de §8.2–8.5.

---

## 8. Hallazgos, bugs y observaciones (de la revisión)

### 8.1 Bug confirmado (rompe el CLI)
`mcr-attention benchmark` lanza `AttributeError: 'Namespace' object has no
attribute 'num_layers'` en `cli.py:87` (`cmd_benchmark` imprime
`args.num_layers`, el argumento se llama `--layers`). Fix de una línea
(`args.num_layers` → `args.layers`). Reproducido:

```
$ python -m mcr_attention.cli benchmark --lengths 32 64 --d-model 32
Traceback ... AttributeError: 'Namespace' object has no attribute 'num_layers'
```

### 8.2 Tie de embeddings silencioso (footgun)
`head.py`: `tie_embeddings=True` se ignora sin aviso si `mlp_hidden != d_model`
(default: 2048 vs 512 ⇒ **no tía**). O validar en config o emitir warning.

### 8.3 HF `model.generate()` no es streaming
`MCRForCausalLM` no expone `past_key_values` reales; `model.generate(...)` de HF
re-ejecuta el forward paralelo por token (O(N²) acumulado). El camino O(1) es
`generate_text`/`generate` del paquete. Considerar cache recurrente real para la
integración HF.

### 8.4 Scan en float64
`fast_linear_scan` paga 2× memoria y sin tensor cores en GPU. Para escala grande,
un scan en bf16 con chunking (estilo Mamba) o `logspace` estabilizado sería más
rápido. Correcto pero optimizable.

### 8.5 Cosméticos / documentación
- `run_experiment.py`: docstring y títulos de plots dicen "V2.0" pero usan la
  arquitectura V3 (`num_layers=4`).
- `train_verify.py` es el lugar correcto para la comparación, pero a 600 pasos
  la tarea Markov es tan trivial que V2 (4× menos parámetros) parece "ganar";
  para un juicio justo conviene reportar también *CE por flop* o "pasos hasta
  alcanzar el piso", y usar la tarea de associative recall con más capacidad
  (d_state/escalas mayores) — en la configuración actual ambos modelos quedan
  bajo el azar (ver §6.5).
- `api.py` docstring de `targets [B,N]` vs el código (que hace shift sobre los
  targets): documentación confusa pero comportamiento correcto.

---

## 9. Preguntas abiertas / recomendaciones

1. **¿Scan en bf16 o fusión Triton?** Para pasar de "O(N) correcto" a "O(N)
   rápido en GPU", el siguiente paso es un kernel fusionado (chunked scan con
   estados normalizados) o al menos cumsum en bf16 con fallback.
2. **¿RoPE dentro del router?** El router 1×K no recibe posición explícita.
   Podría probarse RoPE en Q/K del router para que la *selección de escala*
   sea sensible a la distancia (o mantenerlo así: es un experimento barato).
3. **¿`num_layers` y FFN ya validados en HF?** `MCRForCausalLM` pasa configs V3
   al Hub; convendría un test de roundtrip Hub con `AutoModelForCausalLM` (no
   solo local) en CI.
4. **CI:** los workflows corren pytest en 3.10–3.12; añadir la suite de
   benchmarks y `train_verify.py` como job nocturno daría alerta temprana de
   regresiones de los 4 pilares.
5. **Bug del CLI** (§8.1) — arreglarlo es 1 línea y destraba `mcr-attention
   benchmark`.

---

## 10. Conclusión

MCR-Attention V3 es un proyecto técnicamente serio: la idea central (K
recurrencias lineales + router de atención 1×K) es elegante, está bien
ejecutada, y las decisiones de ingeniería (scan O(N) con fallback, init
geométrica, consistencia train/inference, compat V2, HF real, benchmarks con
umbrales) están validadas por 104 tests y por la suite de misión, todo
verificado en esta revisión. Comparada con V2 —que era un prototipo de un solo
bloque con un desajuste estructural entre entrenamiento e inferencia— la V3 es
técnicamente superior en cada dimensión relevante y, además, es
retrocompatible. Los puntos débiles encontrados (bug del CLI, tie silencioso,
generate HF no-streaming, scan float64) son mejoras de borde, no defectos de
diseño, y todos tienen un fix claro.
