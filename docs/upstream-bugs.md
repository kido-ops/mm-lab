# Bugs found in mbt_gym while porting it

Porting [mbt_gym](https://github.com/JJJerome/mbt_gym) (commit `1e1aa38`, January 2024) to JAX meant
reading every stochastic process line by line. Six behaviours are wrong. Each one is reproduced by a
test in [`tests/test_upstream_bugs.py`](../tests/test_upstream_bugs.py), which asserts the *current*
upstream behaviour, so the test fails once upstream is fixed.

None of them touch the classic market used in the paper (Brownian midprice, Poisson arrivals,
exponential fills); our port agrees with upstream on that market
([`tests/test_env.py::test_matches_original_mbt_gym`](../tests/test_env.py)).

| # | Where | What happens | Fix |
|---|---|---|---|
| 1 | `OuMidpriceModel.update`, `OuJumpMidpriceModel.update` | The mean-reversion term is `-kappa (x - mu)` per step, not `-kappa (x - mu) dt`. With kappa = 1 and dt = 0.01, one step from 100 lands exactly on the mean (0) instead of 99. Every OU-based model (including the short-term alpha models) reverts 1/dt times too fast. | Multiply by `self.step_size`. |
| 2 | `ConstantElasticityOfVarianceMidpriceModel.update` | Noise is drawn with shape `(n,)` and added to state `(n, 1)`, so broadcasting turns the state into `(n, n)` after one step for any n > 1. | Draw `size=(n, 1)`. |
| 3 | `HestonMidpriceModel.update` (and CEV) | Uses the global `np.random` instead of the model's seeded `self.rng`, so runs are not reproducible from `seed`. | Use `self.rng.multivariate_normal` / `self.rng.normal`. |
| 4 | `HestonMidpriceModel._get_max_value` | The "4 standard deviations" bound adds `4 * variance_level * T` (= 0.16) to the price, so the observation bound for the price is 100.16. With observation normalisation on, any price above that maps outside [-1, 1]. | Bound with `4 * initial_price * sqrt(variance_level * T)`. |
| 5 | `TriangularFillFunction._get_fill_probabilities` | `np.max(x, 0)` is a reduction over axis 0, not an element-wise clip at 0, so the function returns one scalar (0.5 in the test) for the whole batch, whatever the depths. | `np.maximum(x, 0)`. |
| 6 | `PowerFillFunction._get_fill_probabilities` | Same `np.max(depths, 0)` mistake: returns shape `(2,)` (column maxima) instead of `(n, 2)`. | `np.maximum(depths, 0)`. |

The JAX port (`mmlab/env.py`) avoids all six by construction: one pure step function with explicit
`dt`, explicit keys, fixed shapes, and full-truncation Euler for the variance.
