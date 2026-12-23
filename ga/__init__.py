import numpy as np

from ga.chromosome import (
    create_random_chromosome,
    decode_chromosome,
    encode_dispatch,
    get_chromosome_summary
)

rng = np.random.default_rng(42)

chromosome = create_random_chromosome(rng)

dispatch = decode_chromosome(chromosome)

reconstructed = encode_dispatch(dispatch)

print("Chromosome length:", len(chromosome))
print("Dispatch shape:", dispatch.shape)
print("Round-trip encoding:", np.allclose(chromosome, reconstructed))
print("\nDispatch preview:")
print(dispatch.head())
print("\nChromosome summary:")
print(get_chromosome_summary(chromosome))