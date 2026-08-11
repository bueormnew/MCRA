#!/usr/bin/env python
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
"""Entrenamiento real (y rápido) de un MCR-Attention V4 en español.

Entrena un modelo pequeño sobre un corpus de texto en español (dominio público,
incluido en este archivo), con tokenización a nivel de carácter, y demuestra que
el modelo **aprende de verdad**: la pérdida baja muy por debajo del azar y la
generación produce texto reconociblemente parecido al corpus.

Corre en CPU en ~1-3 minutos (600 pasos):

    python examples/train_spanish_mini.py --steps 600

Todo el pipeline es V4 nativo:
  * objetivo causal multiposición (un gradiente por token),
  * scan por chunks fp32 + memoria auto (loop en CPU, batched en GPU),
  * ``forward_chunked`` si quieres contextos largos (aquí basta el forward),
  * guardado con ``save_model`` / carga con ``load_model``.

Con una GPU y un corpus mayor, el mismo script escala: sube ``d_model``,
``num_layers`` y ``num_scales`` y usa ``TrainingConfig(use_amp=True)``.
"""

from __future__ import annotations

import argparse
import math

import torch

from mcr_attention import MCRConfig, create_model
from mcr_attention.api import TrainingConfig, Trainer, save_model, load_model, generate, GenerationConfig

# ---------------------------------------------------------------------------
# Corpus en español (dominio público): fragmentos de "El ingenioso hidalgo
# don Quijote de la Mancha" (Miguel de Cervantes, 1605).
# ---------------------------------------------------------------------------
CORPUS = """
En un lugar de la Mancha, de cuyo nombre no quiero acordarme, no ha mucho
tiempo que vivía un hidalgo de los de lanza en astillero, adarga antigua,
rocín flaco y galgo corredor. Una olla de algo más vaca que carnero, salpicón
las más noches, duelos y quebrantos los sábados, lentejas los viernes, algún
palomino de añadidura los domingos, consumían las tres partes de su hacienda.
El resto della concluían sayo de velarte, calzas de velludo para las fiestas,
con sus pantuflos de lo mismo, y los días de entresemana se honraba con su
vellorí de lo más fino. Tenía en su casa una ama que pasaba de los cuarenta,
y una sobrina que no llegaba a los veinte, y un mozo de campo y plaza, que
así ensillaba el rocín como tomaba la podadera. Frisaba la edad de nuestro
hidalgo con los cincuenta años; era de complexión recia, seco de carnes,
enjuto de rostro, gran madrugador y amigo de la caza. Quieren decir que tenía
el sobrenombre de Quijada, o Quesada, que en esto hay alguna diferencia en
los autores que deste caso escriben; aunque por conjeturas verosímiles se
deja entender que se llamaba Quejana. Pero esto importa poco a nuestro
cuento: basta que en la narración dél no se salga un punto de la verdad.
Es, pues, de saber que este sobrenombre hidalgo, los ratos que estaba ocioso,
que eran los más del año, se daba a leer libros de caballerías, con tanta
afición y gusto, que olvidó casi de todo punto el ejercicio de la caza, y
aun la administración de su hacienda. Y llegó a tanto su curiosidad y
desatino en esto, que vendió muchas fanegas de tierra de sembradura para
comprar libros de caballerías en que leer, y así, llevó a su casa todos
cuantos pudo haber dellos. En resolución, él se enfrascó tanto en su
lectura, que se le pasaban las noches leyendo de claro en claro, y los días
de turbio en turbio; y así, del poco dormir y del mucho leer, se le secó el
cerebro, de manera que vino a perder el juicio. Llenósele la fantasía de
todo aquello que leía en los libros, así de encantamentos como de pendencias,
batallas, desafíos, heridas, requiebros, amores, tormentas y disparates
imposibles; y asentósele de tal modo en la imaginación que era verdad toda
aquella máquina de aquellas soñadas invenciones que leía, que para él no
había otra historia más cierta en el mundo.
""".strip()


def make_char_vocab(text: str) -> tuple[list[str], dict[str, int]]:
    chars = sorted(set(text))
    chars = ["<pad>", "<bos>", "<eos>", *[c for c in chars if c not in ("<pad>", "<bos>", "<eos>")]]
    return chars, {c: i for i, c in enumerate(chars)}


def encode(text: str, char_to_id: dict[str, int]) -> torch.Tensor:
    return torch.tensor([char_to_id[c] for c in text], dtype=torch.long)


def main() -> None:
    ap = argparse.ArgumentParser(description="Entrena un MCR-Attention V4 pequeño en español")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--d-state", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--scales", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="ckpt_quijote")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    chars, char_to_id = make_char_vocab(CORPUS)
    id_to_char = {i: c for c, i in char_to_id.items()}
    vocab = len(chars)
    print(f"Corpus: {len(CORPUS):,} caracteres | vocab (chars): {vocab}")

    ids = encode(CORPUS, char_to_id)
    # Entrenamiento: secuencias contiguas (como en un LM real).
    n_seq = ids.numel() // args.seq_len
    ids = ids[: n_seq * args.seq_len].view(-1, args.seq_len)
    n_train = max(1, n_seq - 4)
    train_ids, val_ids = ids[:n_train], ids[n_train:]
    print(f"Secuencias: {n_seq} (train {n_train}, val {ids.shape[0] - n_train})")

    config = MCRConfig(
        vocab_size=vocab, d_model=args.d_model, d_state=args.d_state,
        num_scales=args.scales, num_layers=args.layers,
        scale_min=16, scale_factor=2, dropout=0.05,
        mlp_hidden=0, ffn_hidden=0, max_seq_len=args.seq_len + 1,
    )
    model = create_model(config)
    print(f"Parámetros: {sum(p.numel() for p in model.parameters()):,}")

    train_cfg = TrainingConfig(
        learning_rate=args.lr, warmup_steps=50, num_steps=args.steps,
        batch_size=args.batch_size, log_interval=50, save_interval=100,
        device="auto", lr_schedule="cosine",
    )

    def data_fn():
        idx = torch.randint(0, train_ids.shape[0], (args.batch_size,))
        return train_ids[idx]

    def eval_fn(m):
        m.eval()
        with torch.no_grad():
            logits = m(val_ids)
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, vocab), val_ids[:, 1:].reshape(-1)
            )
        m.train()
        return {"val_loss": round(loss.item(), 3)}

    stats = Trainer(model, train_cfg).fit(data_fn, eval_fn=eval_fn)
    print(f"\nPérdida final: {stats['final_loss']:.3f} "
          f"(azar = ln({vocab}) ≈ {math.log(vocab):.2f})")

    # Guardar + recargar + generar.
    save_model(model, args.out, metadata={"corpus": "quijote", "char_vocab": True})
    loaded = load_model(args.out, device="cpu").eval()

    prompt_ids = [char_to_id[c] for c in "en un lugar de la mancha"]
    tok = generate(loaded, prompt=prompt_ids, config=GenerationConfig(
        max_tokens=220, temperature=0.5, top_k=20, seed=args.seed,
    ))
    text = "".join(id_to_char[t] for t in prompt_ids + tok)
    print("\n--- Generación (warm start del modelo recién entrenado) ---")
    print(text)
    print("----------------------------------------------------------------")


if __name__ == "__main__":
    main()
