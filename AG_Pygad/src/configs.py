

# Tamaño objetivo de reconstrucción
IMG_SIZE = (64, 64)

# Configuración base “estable” para 64x64
BASE_CONFIG = dict(
    sol_per_pop=60,                   # tamaño de población
    num_parents_mating=30,            # número de padres por generación
    num_generations=800,              # generaciones totales
    parent_selection_type="tournament",
    crossover_type="uniform",
    mutation_type="random",
    crossover_probability=0.90,
    mutation_probability=0.15,        # mutación moderada
    mutation_percent_genes=1,         # % de genes mutados por individuo
    keep_parents=6,                   # elitismo
)

# Perfiles/experimentos que sobreescriben parciales del BASE_CONFIG
EXPERIMENTS = {
    # Más rápido para smoke-tests
    "galaxy_64_fast": dict(
        sol_per_pop=40,
        num_parents_mating=20,
        num_generations=400,
    ),

    # Calidad base (usa BASE_CONFIG tal cual)
    "galaxy_64_hq": dict(),

    # Más generaciones (mejor convergencia si hay tiempo)
    "galaxy_64_moregens": dict(
        num_generations=1200
    ),

    # Mayor tasa de mutación si hay estancamiento
    "galaxy_64_moremut": dict(
        mutation_probability=0.25
    ),

    # Variantes para comparar
    "galaxy_64_uniform": dict(
        crossover_type="uniform"
    ),
    "galaxy_64_tournament": dict(
        parent_selection_type="tournament"
    ),
}
