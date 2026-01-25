import jax
import jax.numpy as jnp
print(jax.default_backend())
print(jax.devices())
x = jnp.arange(10.0)
print(f"JAX array: {x}")

# Perform mathematical operations
y = x * x + 2.0
print(f"Result of x*x + 2.0: {y}")

# Matrix multiplication
key = jax.random.PRNGKey(42) # JAX requires explicit PRNG keys
key, subkey = jax.random.split(key)
mat = jax.random.normal(subkey, (4, 4))
result = jnp.dot(mat, mat.T)
print(f"Matrix multiplication result shape: {result.shape}")
