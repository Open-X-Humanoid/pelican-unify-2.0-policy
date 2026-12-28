<p align="center">
  <img src="assets/banner.png" width="100%" alt="Pelican-Unify 2.0 Policy — Closed-loop control for bimanual manipulation">
</p>

<p align="center">
  <strong>Beijing Innovation Center of Humanoid Robotics (X-Humanoid)</strong>
</p>

<p align="center">
  <a href="https://open-x-humanoid.github.io/pelican-unify-2.0-policy/"><img src="site/pages.svg" width="18" height="18" alt="" valign="middle">&nbsp;&nbsp;<strong>Project page</strong></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://huggingface.co/X-Humanoid/Pelican-Unify-2.0-Policy"><img src="site/huggingface.svg" width="20" height="18" alt="" valign="middle">&nbsp;&nbsp;<strong>Hugging Face</strong></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://modelscope.cn/models/X-Humanoid/pelican-unify-2.0-policy"><img src="site/modelscope.png" width="18" height="18" alt="" valign="middle">&nbsp;&nbsp;<strong>ModelScope</strong></a>
</p>

**Pelican-Unify 2.0 Policy** turns a language instruction and live camera views into actions for two robot arms. It keeps a visual record of the starting scene and recent movements so it can plan the next step from what actually happened.

<p align="center">
  <a href="#robodojo-post-training"><strong>Post-training</strong></a> &nbsp; · &nbsp;
  <a href="#real-robot-demos"><strong>Real robots</strong></a> &nbsp; · &nbsp;
  <a href="#architecture"><strong>Architecture</strong></a> &nbsp; · &nbsp;
  <a href="#benchmarks"><strong>Benchmarks</strong></a> &nbsp; · &nbsp;
  <a href="#grasp-recovery"><strong>Recovery</strong></a> &nbsp; · &nbsp;
  <a href="#scene-generalization"><strong>Generalization</strong></a> &nbsp; · &nbsp;
  <a href="#data-pipeline"><strong>Data pipeline</strong></a>
</p>

<p align="center">
  <a href="assets/teaser.png"><img src="assets/teaser.png" width="100%" alt="Pelican-Unify 2.0 pretraining data: 8,800 hours of egocentric video (39%) and 13,800 hours of robot demonstrations (61%), with the unified policy and its training targets."></a>
</p>

**Learning from human and robot demonstrations.** The left panel shows the share of recorded hours by source. Human hands and robot grippers share an end-effector representation. The right panel pairs future frames with recorded movements of both arms in a color-sorting demonstration.

<p align="center">
  <a href="https://open-x-humanoid.github.io/pelican-unify-2.0-policy/#robots"><img src="assets/previews/real-robots.webp" width="100%" alt="Robots stack three blocks, fill the missing digit in 9 + 8 = 17 and play a rainbow xylophone."></a>
  <br>
  <a href="https://open-x-humanoid.github.io/pelican-unify-2.0-policy/#stacking">Follow the plan</a> &nbsp; · &nbsp;
  <a href="https://open-x-humanoid.github.io/pelican-unify-2.0-policy/#equations">Compare equations</a> &nbsp; · &nbsp;
  <a href="https://open-x-humanoid.github.io/pelican-unify-2.0-policy/#xylophone">Compare camera views</a>
</p>

## Real robot demos

On the [project page](https://open-x-humanoid.github.io/pelican-unify-2.0-policy/#robots), move one timeline to inspect both videos at the same instant. The previews above are accelerated. These selected trials use different robot platforms and policy variants.

| Task | What to look for | Watch |
|:--|:--|:--|
| **Block stacking** · Tiangong 3.0 | The purple stack starts with the left arm and the orange stack starts with the right. The red and green boxes mark the pick and placement targets. | [Purple → green → yellow](assets/videos/blocks-id.mp4) · [Orange → yellow → blue](assets/videos/blocks-ood.mp4) |
| **Equations** · Tiangong 3.0 | Both examples need the block marked **1**. Its role changes from a missing addend to the tens digit of the answer. | [□ + 7 = 8](assets/videos/equation-id.mp4) · [9 + 8 = □7](assets/videos/equation-ood.mp4) |
| **Xylophone** · AgileX PiPER | Follow the mallet from the front and left wrist across three table surfaces. | [Synchronized views](https://open-x-humanoid.github.io/pelican-unify-2.0-policy/#xylophone) |
| **Towel folding** | The same two folds appear in a new layout and with reworded instructions. A third clip starts after the first fold. | [Layout, wording and recovery](https://open-x-humanoid.github.io/pelican-unify-2.0-policy/#towel) |

## Architecture

Consider a desk with a mouse, a keyboard and an alarm clock. Once the mouse is on its pad, the robot needs to switch to the keyboard. The first frame shows where everything started. Recent views show which part of the instruction the robot has already carried out.

[![Joint pretraining architecture with a VLM and MM-DiT, task targets and attention masks.](assets/figures/inference_overview.png)](https://raw.githubusercontent.com/Open-X-Humanoid/pelican-unify-2.0-policy/main/assets/figures/inference_overview.png)

[View the full-resolution diagram (3840 × 1881 PNG)](https://raw.githubusercontent.com/Open-X-Humanoid/pelican-unify-2.0-policy/main/assets/figures/inference_overview.png)

1. **Think.** Given the initial scene and the full instruction, the vision-language model identifies the objects and the order of operations.
2. **Plan.** The model compares the latest views with the initial frame and recent plans. It selects a subtask and marks the starting and target regions for the movement.
3. **Execute.** A Cosmos diffusion transformer uses action queries, robot state and visual observations to jointly predict future video and a 32-step action chunk. New observations inform the next plan.

The three stages share Qwen3.5 weights and use different prompts. A Wan2.2 VAE encodes the first frame and recent visual history, which occupy separate positions before the current observation.

## RoboDojo post-training

The [training code](src/pelican/train.py) adapts the released base policy to dual-arm ARX X5 manipulation. The policy takes an instruction, three camera views and measured robot states. It predicts 32 end-effector commands per arm for execution at 25 Hz.

1. [Install the package and download the weights](docs/installation.md). Use `Base/` for training or `RoboDojo/` for evaluation. Both use the shared model assets.
2. [Prepare the 3,500 demonstrations](docs/training.md#data) and [check one batch on a single GPU](docs/training.md#one-batch-check).
3. [Launch distributed training](docs/training.md#reference-recipe) or [evaluate the trained policy](docs/evaluation.md#one-task) in RoboDojo.

[Training configuration](configs/robodojo.toml) · [Python API](docs/evaluation.md#python-api) · [Validation](docs/validation.md) · [Contributing](docs/CONTRIBUTING.md)

## Benchmarks

### RoboExam · T3 results · CK17451

| Setting | Successes / scored episodes | Reported SR ↑ | Subtask score ↑ |
|:--|--:|--:|--:|
| In-distribution (ID) | 43/120 | 35.83% | 39.58 |
| Visual OOD | 16/120 | 13.33% | 18.29 |
| Semantic OOD | 41/120 | 34.17% | 40.83 |
| Behavioral OOD | 32/119 | 26.67% | 33.40 |
| **OOD mean** | **89/359** | **24.72%** | **30.84** |
| Recovery | 26/120 | 21.67% | 28.00 |
| **T3 overall** | **158/599** | **26.33%** | **32.02** |

The OOD mean gives equal weight to visual, semantic and behavioral shifts. Episode counts are pooled. Reported success rates (SR) follow the evaluation summary and can differ from the fraction of scored episodes that succeeded.

### Side-by-side comparisons

Each pair shows a reference run on the left and a variation on the right. These are qualitative comparisons. Select a pair for the original recording.

**Visual variation · Place the figure between two objects**

[![The right arm places a small figure between a dark cylinder and a bowl, first on a clear table and then among distractors.](assets/previews/between-references.webp)](assets/videos/between-references.mp4)

The same two landmarks define the destination, even when more objects surround them.

<details>
<summary><strong>Behavioral variation · Press by number</strong></summary>

The cards change from 1 and 9 to 5 and 3. Watch how the sequence of button presses changes.

[![Two different number pairs and the corresponding button presses.](assets/previews/press-by-number.webp)](assets/videos/press-by-number.mp4)

</details>

<details>
<summary><strong>Instruction variation · Set button colors</strong></summary>

Both scenes start with two pink buttons. The requested color pattern changes which side the robot reaches for first.

[![The robot starts on opposite sides of the same two-button layout.](assets/previews/button-colors.webp)](assets/videos/button-colors.mp4)

</details>

### RoboDojo

| Model | Verified score | Success rate | Episodes |
|---|---:|---:|---:|
| Pelican-Unify 2.0 policy | **33.03 ± 0.38** | **26.24% ± 0.42 pp** | 6,300 |

These results correspond to the [RoboDojo weights](https://huggingface.co/X-Humanoid/Pelican-Unify-2.0-Policy/tree/main/RoboDojo) across 42 tasks and three seeds. The five dimensions have equal weight. The ± values give the standard deviation across seeds. See the [per-task results](docs/results/README.md) and [results JSON](docs/results/robodojo.json).

Official RoboDojo results for **Pelican-Unify 2.0 Nano Preview** are pending.

## Grasp recovery

Watch the object when the fingers first close. In each example, the same hand makes a second attempt on the same object. Select a preview for the synchronized wrist view, or [jump to the miss, retry or lift on the project page](https://open-x-humanoid.github.io/pelican-unify-2.0-policy/#recovery).

<p align="center">
  <a href="assets/videos/classify-objects-2413.mp4"><img src="assets/previews/classify-objects-2413.webp" width="100%" alt="Head and right wrist views of a missed grasp, a second approach and a successful placement in the red tray."></a>
  <br>
  <strong>The first grasp tips the object over.</strong> The right gripper returns at a new angle and lifts it into the red tray.<br>
  <a href="assets/videos/classify-objects-2413.mp4">Watch at normal speed</a>
</p>

| Desk organizer | Object pickup | Pen holder |
|:---:|:---:|:---:|
| [![The left hand returns to a green figurine beside the keyboard.](assets/previews/organize-table-955.webp)](assets/videos/organize-table-955.mp4) | [![A brown object topples and the left hand tries again.](assets/previews/general-pickup-065.webp)](assets/videos/general-pickup-065.mp4) | [![The left gripper changes its angle to pick up a white pen.](assets/previews/fill-pen-holder-105.webp)](assets/videos/fill-pen-holder-105.mp4) |
| [Regrasp the figurine](assets/videos/organize-table-955.mp4) | [Lift the toppled object](assets/videos/general-pickup-065.mp4) | [Pick up the pen](assets/videos/fill-pen-holder-105.mp4) |

These clips come from selected successful runs across policy variants. We added the stage labels for playback. The examples illustrate individual recoveries and do not measure how often the policy recovers.

## Scene generalization

The four successful runs below show changes in surface texture, object appearance and surrounding clutter. Select any accelerated preview for the full episode at normal speed.

| Fold a plaid shirt | Stack blue bowls |
|:---:|:---:|
| [![The arms fold a plaid shirt on a pink wood-grain table.](assets/previews/fold-clothes.webp)](assets/videos/fold-clothes.mp4) | [![Blue bowls on a purple honeycomb surface among scattered objects.](assets/previews/stack-bowls.webp)](assets/videos/stack-bowls.mp4) |
| **Store headphones and a laptop** | **Order nesting dolls by size** |
| [![The robot stores blue headphones and a laptop on a bright pink desk.](assets/previews/laptop-and-headphones.webp)](assets/videos/laptop-and-headphones.mp4) | [![The left arm orders small red dolls on a mottled surface.](assets/previews/nesting-dolls.webp)](assets/videos/nesting-dolls.mp4) |

## Data pipeline

### From demonstrations to training targets

The pipeline checks camera stability and grasp visibility, aligns egocentric hand motion with a shared end-effector representation, and annotates subtasks with refined temporal boundaries.

[![Quality control, egocentric processing and subtask annotation prepare training targets.](assets/figures/data-pipeline.png)](assets/figures/data-pipeline.png)

These signals support language, video and action learning. During execution training, the diffusion transformer predicts video and actions together through flow matching. A stop-gradient at the language interface keeps the execution loss from updating the language model.

## License

The RoboDojo code is available under [Apache 2.0](LICENSE). See [component notices](docs/licenses/README.md) for third-party terms. The model weights and demonstrations are distributed separately.

---

<p align="center">
  <strong>Explore Pelican-Unify 2.0</strong><br>
  <a href="https://github.com/Open-X-Humanoid/pelican-unify-2.0">Video generation</a> &nbsp; · &nbsp;
  <a href="https://github.com/Open-X-Humanoid">Open X-Humanoid</a> &nbsp; · &nbsp;
  <a href="https://robodojo-benchmark.com/">RoboDojo benchmark</a>
</p>
