# Transformer objective ablation

> Generated: 2026-12-06T11:10:59.059130+00:00

## Conclusion

Best objective: `reg_ce` with `aux_class_lambda=0.05` and `direction_lambda=0.0`.

The regression head remains the primary output for continuous log-ratio scoring. The auxiliary CE head is evaluated by `aux_acc_3cls`, `aux_tie_recall`, and hard-pair behavior.

## Trial table

| objective | aux λ | dir λ | test MAE | test R2 | test dir | test 3cls | aux 3cls | aux tie recall | O2-O3 3cls | O2-O3 aux | O2-O3 tie recall | score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reg_only | 0.00 | 0.00 | 0.3188 | 0.8241 | 0.8730 | 0.8465 | 0.5354 | 0.0000 | 0.8182 | 0.8182 | 0.0000 | 3.4936 |
| reg_ce | 0.05 | 0.00 | 0.3188 | 0.8187 | 0.8811 | 0.8465 | 0.8110 | 0.2000 | 0.8182 | 0.8182 | 1.0000 | 4.8497 |
| reg_ce | 0.10 | 0.00 | 0.3179 | 0.8249 | 0.9016 | 0.8386 | 0.7874 | 0.0000 | 0.8182 | 0.7727 | 0.0000 | 3.9558 |
| reg_ce | 0.20 | 0.00 | 0.3160 | 0.8251 | 0.8770 | 0.8189 | 0.7913 | 0.0000 | 0.8182 | 0.7727 | 0.0000 | 3.9209 |
| reg_ce | 0.30 | 0.00 | 0.3378 | 0.7974 | 0.8607 | 0.8110 | 0.7913 | 0.0000 | 0.8182 | 0.7727 | 0.0000 | 3.8931 |

## Selection rule

The ranking favors higher auxiliary three-class accuracy, regression-derived three-class accuracy, O2-O3 auxiliary accuracy, O2-O3 tie recall, and direction accuracy, with a small penalty for MAE. This is a model-selection aid; final single-program scoring must still be checked against proxy and time scores.
