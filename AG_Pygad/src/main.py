# GA de reconstrucción 64x64
import os
import argparse
import csv
import json
import time
import math
from typing import Tuple, List

import numpy as np
from PIL import Image
import pygad

from utils import (
    load_target_image,
    solution_to_image,
    ensure_dir,
    timestamp,
)

# ===================== Rutas por defecto =====================
HERE = os.path.dirname(os.path.abspath(__file__))
DEF_TARGET = os.path.normpath(os.path.join(HERE, "..", "data", "target.png"))
DEF_OUTDIR = os.path.normpath(os.path.join(HERE, "..", "outputs"))

# ===================== CLI =====================
def build_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstrucción de imagen con Algoritmo Genético (PyGAD) usando seeding y fitness multiescala."
    )
    parser.add_argument(
        "--exp-name",
        dest="exp_name",
        type=str,
        required=True,
        help="Nombre del perfil de experimento definido en configs.py",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=DEF_TARGET,
        help="Ruta a la imagen objetivo (por defecto: data/target.png)",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=DEF_OUTDIR,
        help="Carpeta de salida para artefactos (PNG/JSON/CSV)",
    )
    return parser.parse_args()


# ===================== Fitness multiescala =====================
def _mse(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    return float(np.mean((a - b) ** 2))


def _downsample(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Redimensiona usando BICUBIC y regresa np.uint8."""
    pil = Image.fromarray(img)
    return np.array(pil.resize(size, Image.BICUBIC), dtype=np.uint8)


def multiscale_fitness_builder(target_np: np.ndarray, img_size: Tuple[int, int]):
    """
    Crea una función de fitness que combina MSE a escala completa y reducida.
    Ponderaciones: 0.60 (full) + 0.30 (16x16) + 0.10 (8x8).
    """
    h, w, c = target_np.shape
    target_16 = _downsample(target_np, (16, 16))
    target_8 = _downsample(target_np, (8, 8))

    def fitness_fn(ga_instance, solution, sol_idx):
        cand = np.clip(np.rint(solution), 0, 255).astype(np.uint8).reshape((h, w, c))
        e_full = _mse(cand, target_np)
        e_16 = _mse(_downsample(cand, (16, 16)), target_16)
        e_8 = _mse(_downsample(cand, (8, 8)), target_8)
        err = 0.60 * e_full + 0.30 * e_16 + 0.10 * e_8
        # Maximizar fitness = 1/(1+error)
        return 1.0 / (1.0 + err)

    return fitness_fn


# ===================== Seeding de población =====================
def seeded_population_factory(
    target_np: np.ndarray,
    img_size: Tuple[int, int],
    pop_size: int,
    seed_fraction: float = 0.85,
    jitter_std: float = 6.0,
    scales: Tuple[int, ...] = (12, 16, 24, 32, 48),
) -> np.ndarray:
    """
    Genera población inicial mixta:
      - ~85% semillas a partir de target reducido + ruido gaussiano suave.
      - ~15% individuos aleatorios uniformes.
    """
    h, w, c = target_np.shape
    num_genes = h * w * c

    n_seed = max(1, int(pop_size * seed_fraction))
    rng = np.random.default_rng(42)  # coherente con semilla global del GA

    seeds: List[np.ndarray] = []
    for i in range(n_seed):
        s = scales[i % len(scales)]
        base = Image.fromarray(target_np).resize((s, s), Image.BICUBIC).resize(img_size, Image.BICUBIC)
        base_f = np.array(base, dtype=np.float32).reshape(-1)
        noise = rng.normal(loc=0.0, scale=jitter_std, size=base_f.shape).astype(np.float32)
        cand = np.clip(base_f + noise, 0, 255)
        seeds.append(cand)

    n_rand = pop_size - n_seed
    if n_rand > 0:
        rnd = rng.uniform(0, 255, size=(n_rand, num_genes)).astype(np.float32)
        seeds.extend(list(rnd))

    return np.vstack(seeds).astype(np.float32)


# ===================== Runner =====================
def main():
    args = build_cli()

    # Cargar configuración
    from configs import EXPERIMENTS, BASE_CONFIG, IMG_SIZE

    if args.exp_name not in EXPERIMENTS:
        raise SystemExit(f"[ERROR] El experimento '{args.exp_name}' no está definido en configs.py")

    # Fusionar perfil con base
    cfg = dict(BASE_CONFIG)
    cfg.update(EXPERIMENTS[args.exp_name])

    # Validar entrada
    if not os.path.isfile(args.target):
        raise SystemExit(f"[ERROR] No se encontró la imagen objetivo:\n  {os.path.abspath(args.target)}")

    # Datos del problema
    target_np, _ = load_target_image(args.target, size=IMG_SIZE)
    h, w, c = target_np.shape
    num_genes = h * w * c

    print("========= GA Image Rebuild =========")
    print(f"Experimento:  {args.exp_name}")
    print(f"IMG_SIZE:     {IMG_SIZE}")
    print(f"Genes:        {num_genes}")
    print(f"Target:       {os.path.abspath(args.target)}")
    print(f"Out dir:      {os.path.abspath(args.outdir)}")
    print(f"Config:       {json.dumps(cfg, ensure_ascii=False)}")
    print("====================================")

    # Fitness
    fitness_func = multiscale_fitness_builder(target_np, IMG_SIZE)

    # Población inicial (seeding)
    pop_size = int(cfg["sol_per_pop"])
    initial_pop = seeded_population_factory(
        target_np=target_np,
        img_size=IMG_SIZE,
        pop_size=pop_size,
        seed_fraction=0.85,
        jitter_std=6.0,
        scales=(12, 16, 24, 32, 48),
    )

    # Log por generación
    fitness_log: List[Tuple[int, float]] = []

    def _on_generation(ga_instance: pygad.GA):
        gen = ga_instance.generations_completed
        best_f = ga_instance.best_solution()[1]
        fitness_log.append((gen, float(best_f)))

    # Construcción GA
    ga = pygad.GA(
        num_generations=int(cfg["num_generations"]),
        sol_per_pop=pop_size,
        num_parents_mating=int(cfg["num_parents_mating"]),
        num_genes=num_genes,
        fitness_func=fitness_func,
        initial_population=initial_pop,
        gene_space={"low": 0, "high": 255},
        gene_type=int,
        parent_selection_type=cfg["parent_selection_type"],
        crossover_type=cfg["crossover_type"],
        mutation_type=cfg["mutation_type"],
        crossover_probability=float(cfg["crossover_probability"]),
        mutation_probability=float(cfg["mutation_probability"]),
        mutation_percent_genes=int(cfg["mutation_percent_genes"]),
        keep_parents=int(cfg["keep_parents"]),
        on_generation=_on_generation,
        save_solutions=False,
        random_seed=42,  # resultados reproducibles
    )

    # Entrenamiento
    t0 = time.time()
    ga.run()
    elapsed = time.time() - t0

    # Mejor solución
    best_solution, best_fitness, _ = ga.best_solution()
    best_img = solution_to_image(best_solution, (h, w, c))
    best_np = np.array(best_img, dtype=np.uint8)

    # Métricas finales
    final_mse = _mse(best_np, target_np)
    final_psnr = (20.0 * math.log10(255.0) - 10.0 * math.log10(final_mse)) if final_mse > 0 else float("inf")

    # Salidas
    ensure_dir(args.outdir)
    tag = timestamp()
    prefix = os.path.join(args.outdir, f"{args.exp_name}_{tag}")

    best_img.save(prefix + "_best.png")

    with open(prefix + "_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "exp_name": args.exp_name,
                "config": cfg,
                "img_size": list(IMG_SIZE),
                "num_genes": num_genes,
                "best_fitness": float(best_fitness),
                "final_mse": final_mse,
                "final_psnr": final_psnr,
                "elapsed_sec": elapsed,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(prefix + "_fitness.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "best_fitness"])
        writer.writerows(fitness_log)

    print(
        f"[OK] {args.exp_name} | fitness={best_fitness:.6f} | MSE={final_mse:.2f} | "
        f"PSNR={final_psnr:.2f} dB | time={elapsed:.1f}s"
    )
    print(f"Imagen:   {prefix}_best.png")
    print(f"Métricas: {prefix}_metrics.json")
    print(f"Fitness:  {prefix}_fitness.csv")


if __name__ == "__main__":
    main()
