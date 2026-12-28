# RoboDojo Verified · Pelican-Unify 2.0 policy

The native simulator scored 6,300 episodes across 42 tasks and three seeds. Each task has 50 episodes per seed. Generalization uses 25 base and 25 random layouts. The five dimensions have equal weight. The uncertainty below is the population standard deviation across the three seed means.

The scores come from the original evaluation. The [scoring script](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/scripts/internal/summarize_result.py) and [machine-readable results](robodojo.json) specify the protocol. No VLM judging was used.

| Dimension | Tasks | Score | Success (%) |
|---|---:|---:|---:|
| Generalization | 12 | 30.26 ± 0.50 | 23.06 ± 0.16 |
| Precision | 8 | 40.44 ± 0.48 | 32.08 ± 0.72 |
| Long-Horizon | 8 | 46.26 ± 1.23 | 29.00 ± 1.08 |
| Memory | 6 | 46.17 ± 1.45 | 45.89 ± 1.40 |
| Open | 8 | 2.03 ± 0.69 | 1.17 ± 0.62 |
| **Overall** | **42** | **33.03 ± 0.38** | **26.24 ± 0.42** |

| Task | Dimension | Episodes | Score | Success (%) |
|---|---|---:|---:|---:|
| `stack_bowls` | Generalization | 150 | 63.50 | 58.00 |
| `push_T` | Generalization | 150 | 0.00 | 0.00 |
| `pack_objects_into_box` | Generalization | 150 | 36.87 | 12.00 |
| `fold_clothes` | Generalization | 150 | 21.73 | 18.67 |
| `hang_mugs` | Generalization | 150 | 26.47 | 14.00 |
| `sweep_blocks` | Generalization | 150 | 4.67 | 4.67 |
| `pour_liquid_into_cup` | Generalization | 150 | 40.00 | 40.00 |
| `make_toast` | Generalization | 150 | 44.83 | 28.67 |
| `arrange_largest_number` | Generalization | 150 | 9.60 | 4.67 |
| `sort_nesting_dolls_by_size` | Generalization | 150 | 6.00 | 6.00 |
| `store_laptop_and_headphones` | Generalization | 150 | 63.33 | 48.67 |
| `stack_blocks` | Generalization | 150 | 46.13 | 41.33 |
| `fasten_screws` | Precision | 150 | 58.00 | 29.33 |
| `plug_in_charger` | Precision | 150 | 9.33 | 9.33 |
| `insert_tubes` | Precision | 150 | 65.20 | 50.00 |
| `pour_balls_into_vase` | Precision | 150 | 52.67 | 52.67 |
| `play_Xylophone` | Precision | 150 | 0.00 | 0.00 |
| `deposit_coin` | Precision | 150 | 28.67 | 22.67 |
| `insert_key` | Precision | 150 | 16.13 | 1.33 |
| `build_tower` | Precision | 150 | 93.53 | 91.33 |
| `put_bottles_into_dustbin` | Long-Horizon | 150 | 95.60 | 93.33 |
| `fill_pen_holder` | Long-Horizon | 150 | 40.20 | 18.67 |
| `classify_objects` | Long-Horizon | 150 | 31.13 | 20.67 |
| `play_tic_tac_toe` | Long-Horizon | 150 | 85.43 | 49.33 |
| `fill_egg_holder` | Long-Horizon | 150 | 18.23 | 2.00 |
| `organize_table` | Long-Horizon | 150 | 72.17 | 28.00 |
| `make_kong` | Long-Horizon | 150 | 20.00 | 20.00 |
| `play_stacking_toy` | Long-Horizon | 150 | 7.33 | 0.00 |
| `cover_blocks` | Memory | 150 | 97.17 | 96.67 |
| `match_and_pick_from_conveyor` | Memory | 150 | 66.67 | 66.67 |
| `swap_blocks` | Memory | 150 | 70.67 | 70.67 |
| `swap_T` | Memory | 150 | 36.00 | 36.00 |
| `press_by_number` | Memory | 150 | 4.00 | 4.00 |
| `imitate_sorting_sequence` | Memory | 150 | 2.50 | 1.33 |
| `align_blocks` | Open | 150 | 0.00 | 0.00 |
| `general_pickup` | Open | 150 | 7.33 | 7.33 |
| `stack_blocks_by_language` | Open | 150 | 3.47 | 0.67 |
| `solve_equation` | Open | 150 | 0.00 | 0.00 |
| `classify_objects_by_language` | Open | 150 | 4.33 | 1.33 |
| `pick_from_conveyor_by_image` | Open | 150 | 0.00 | 0.00 |
| `store_tools_in_toolbox` | Open | 150 | 1.00 | 0.00 |
| `pour_by_language` | Open | 150 | 0.13 | 0.00 |
