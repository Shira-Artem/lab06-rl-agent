# Все эксперименты DQN

| Параметр DQN | baseline-100k | low-lr-200k | soft-target-100k | stable-200k | tuned-zoo-100k | zoo-50k-seed0 |
|---|---:|---:|---:|---:|---:|---:|
| learning_rate | 0.001 | 0.0001 | 0.0003 | 0.0005 | 0.0023 | 0.0023 |
| buffer_size | 50000 | 50000 | 10000 | 50000 | 100000 | 100000 |
| batch_size | 32 | 64 | 128 | 64 | 64 | 64 |
| learning_starts | 100 | 1000 | 1000 | 1000 | 1000 | 1000 |
| train_freq | 4 | 4 | 4 | 4 | 256 | 256 |
| gradient_steps | 1 | 1 | 1 | 1 | 128 | 128 |
| target_update_interval | 10000 | 1000 | 4 | 250 | 10 | 10 |
| tau | 1.0 | 1.0 | 0.005 | 1.0 | 1.0 | 1.0 |
| exploration_fraction | 0.2 | 0.3 | 0.1 | 0.3 | 0.16 | 0.16 |
| exploration_initial_eps | 1.0 | 1.0 | 0.9 | 1.0 | 1.0 | 1.0 |
| exploration_final_eps | 0.05 | 0.01 | 0.01 | 0.02 | 0.04 | 0.04 |
| net_arch | [64, 64] | [64, 64] | [128, 128] | [64, 64] | [256, 256] | [256, 256] |
| total_timesteps | 100000 | 200000 | 100000 | 200000 | 100000 | 50000 |
| seed | 42 | 42 | 42 | 42 | 42 | 0 |

Финальная проверка использует seed 10000–10009; итоговые seed 900000–900019 открыты после выбора.

- baseline-100k: seed=42, номинально 100000, фактически 100000 шагов, финальная проверочная награда 104.7.
- low-lr-200k: seed=42, номинально 200000, фактически 200000 шагов, финальная проверочная награда 78.1.
- soft-target-100k: seed=42, номинально 100000, фактически 100000 шагов, финальная проверочная награда 130.2.
- stable-200k: seed=42, номинально 200000, фактически 200000 шагов, финальная проверочная награда 11.2.
- tuned-zoo-100k: seed=42, номинально 100000, фактически 100096 шагов, финальная проверочная награда 74.8.
- zoo-50k-seed0: seed=0, номинально 50000, фактически 50176 шагов, финальная проверочная награда 16.0.

Полная сравнительная таблица: [all_experiments.csv](../results/all_experiments.csv).
Правило выбора и контрольные суммы: [selection.json](../results/selection.json).

Параметры изменялись совместно; из этой серии нельзя выделить вклад одного изменения.

- [baseline-100k](../results/experiments/dqn/baseline-100k/config.yaml): конфигурация запуска.
- [low-lr-200k](../results/experiments/dqn/low-lr-200k/config.yaml): конфигурация запуска.
- [soft-target-100k](../results/experiments/dqn/soft-target-100k/config.yaml): конфигурация запуска.
- [stable-200k](../results/experiments/dqn/stable-200k/config.yaml): конфигурация запуска.
- [tuned-zoo-100k](../results/experiments/dqn/tuned-zoo-100k/config.yaml): конфигурация запуска.
- [zoo-50k-seed0](../results/experiments/dqn/zoo-50k-seed0/config.yaml): конфигурация запуска.
