<p align="center">
  <img src="assets/banner.png" width="100%" alt="Pelican-Unify 2.0 Policy — Closed-loop control for bimanual manipulation">
</p>

<p align="center">
  <strong>Beijing Innovation Center of Humanoid Robotics (X-Humanoid)</strong><br>
  <a href="#how-it-works">Architecture</a> &nbsp; · &nbsp;
  <a href="#robodojo-results">Results</a> &nbsp; · &nbsp;
  <a href="#grasp-recovery">Recovery</a> &nbsp; · &nbsp;
  <a href="#scene-generalization">Generalization</a> &nbsp; · &nbsp;
  <a href="#roboexam">RoboExam</a> &nbsp; · &nbsp;
  <a href="#training">Training</a>
</p>

**Pelican-Unify 2.0 Policy** turns a language instruction and live camera views into actions for two robot arms. It keeps a visual record of the starting scene and recent movements so it can plan the next step from what actually happened.

<p align="center">
  <a href="assets/videos/classify-objects-2413.mp4"><img src="assets/previews/classify-objects-2413.webp" width="100%" alt="Head and right wrist views of a missed grasp, a second approach and a successful placement in the red tray."></a>
  <br>
  <strong>The first grasp tips the object over.</strong> The right gripper returns at a new angle and lifts it into the red tray.<br>
  <a href="assets/videos/classify-objects-2413.mp4">Watch at normal speed</a> &nbsp; · &nbsp; <a href="#grasp-recovery">Three more recoveries</a>
</p>

## How it works

Consider a desk with a mouse, a keyboard and an alarm clock. Once the mouse is on its pad, the robot needs to switch to the keyboard. The first frame shows where everything started. Recent views show which part of the instruction the robot has already carried out.

[![Think, Plan and Execute share a Qwen3.5 model. Visual memory, the current view, action queries and robot state condition a Cosmos diffusion transformer.](assets/figures/think-plan-execute.png)](assets/figures/think-plan-execute.png)

1. **Think.** Given the initial scene and the full instruction, the vision-language model identifies the objects and the order of operations.
2. **Plan.** The model compares the latest views with the initial frame and recent plans. It selects a subtask and marks the starting and target regions for the movement.
3. **Execute.** A Cosmos diffusion transformer uses action queries, robot state and visual observations to jointly predict future video and a 32-step action chunk. New observations inform the next plan.

The three stages share Qwen3.5 weights and use different prompts. A Wan2.2 VAE encodes the first frame and recent visual history, which occupy separate positions before the current observation.

## RoboDojo results

We evaluated **Pelican-Unify 2.0 Nano Preview** locally on RoboDojo with the ARX X5 robot across three seeds. The policy earned **52.79 / 100** overall and completed **47.12%** of episodes. Memory was its strongest category, with a **74.56%** success rate.

![RoboDojo success rates and scores across five capabilities. Exact values and standard deviations are available below.](assets/robodojo.png)

<details>
<summary><strong>Full results with variation across seeds</strong></summary>

The table reports mean ± standard deviation across seeds. Success rate counts completed episodes. Score also gives credit for partial progress where the task allows it.

| Capability | Success rate (%) ↑ | Score / 100 ↑ |
|:--|--:|--:|
| Generalization | 53.44 ± 0.68 | 59.19 ± 0.13 |
| Precision | 40.50 ± 1.54 | 47.73 ± 1.31 |
| Long-Horizon | 43.67 ± 2.25 | 58.14 ± 1.12 |
| Memory | 74.56 ± 3.01 | 75.00 ± 3.05 |
| Open | 23.42 ± 1.23 | 23.88 ± 1.25 |
| **Overall** | **47.12 ± 0.53** | **52.79 ± 0.39** |

</details>

## Grasp recovery

Watch the object when the fingers first close. In each example, the same hand makes a second attempt on the same object. Select a preview to see the synchronized wrist view at normal speed.

| Desk organizer | Object pickup | Pen holder |
|:---:|:---:|:---:|
| [![The left hand returns to a green figurine beside the keyboard.](assets/previews/organize-table-955.webp)](assets/videos/organize-table-955.mp4) | [![A brown object topples and the left hand tries again.](assets/previews/general-pickup-065.webp)](assets/videos/general-pickup-065.mp4) | [![The left gripper changes its angle to pick up a white pen.](assets/previews/fill-pen-holder-105.webp)](assets/videos/fill-pen-holder-105.mp4) |
| [Regrasp the figurine](assets/videos/organize-table-955.mp4) | [Lift the toppled object](assets/videos/general-pickup-065.mp4) | [Pick up the pen](assets/videos/fill-pen-holder-105.mp4) |

These clips come from selected successful runs across policy variants. We added the stage labels for playback. The examples illustrate individual recoveries and do not measure how often the policy recovers.

## Scene generalization

In the Generalization split, success fell from **60.44%** in standard scenes to **46.44%** in randomized scenes. The four successful runs below show changes in surface texture, object appearance and surrounding clutter. Select any accelerated preview for the full episode at normal speed.

| Fold a plaid shirt | Stack blue bowls |
|:---:|:---:|
| [![The arms fold a plaid shirt on a pink wood-grain table.](assets/previews/fold-clothes.webp)](assets/videos/fold-clothes.mp4) | [![Blue bowls on a purple honeycomb surface among scattered objects.](assets/previews/stack-bowls.webp)](assets/videos/stack-bowls.mp4) |
| **Store headphones and a laptop** | **Order nesting dolls by size** |
| [![The robot stores blue headphones and a laptop on a bright pink desk.](assets/previews/laptop-and-headphones.webp)](assets/videos/laptop-and-headphones.mp4) | [![The left arm orders small red dolls on a mottled surface.](assets/previews/nesting-dolls.webp)](assets/videos/nesting-dolls.mp4) |

## RoboExam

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

## Training

### Joint video and action pretraining

We use the same manipulation sequence to ask three questions. What happened? What should the robot do next? Which motions would carry out that plan?

[![Pretraining alternates language and execution updates. The figure shows supervision for understanding, planning and execution, along with the attention masks.](assets/figures/pretraining.png)](assets/figures/pretraining.png)

The language model learns to describe past actions and plan future ones. During execution training, the diffusion transformer receives the plan, observations and history, then learns to predict video and actions together through flow matching. A stop-gradient at the language interface keeps the execution loss from updating the language model.

<details>
<summary><strong>Subtask planning study · Data mixture and supervision</strong></summary>

In a separate planning study, we fine-tuned Qwen3-VL-8B-Instruct on 161,946 examples.

| Training examples | Count | Share |
|:--|--:|--:|
| Visual understanding, spatial reasoning and embodied tasks | 121,946 | 75.3% |
| Structured subtask planning from ten sources | 40,000 | 24.7% |

Each planning example pairs an image and task goal with a 5–30 second prediction window. The target describes the goal, the ordered steps, the scene and the objects. We checked that the time window matched the action labels and that left and right arm references were consistent.

</details>

---

<p align="center">
  <strong>Explore Pelican-Unify 2.0</strong><br>
  <a href="https://github.com/Open-X-Humanoid/pelican-unify-2.0">Video generation</a> &nbsp; · &nbsp;
  <a href="https://github.com/Open-X-Humanoid">Open X-Humanoid</a> &nbsp; · &nbsp;
  <a href="https://robodojo-benchmark.com/">RoboDojo benchmark</a>
</p>
