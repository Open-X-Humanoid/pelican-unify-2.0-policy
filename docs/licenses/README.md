# Third-party components

The [Apache-2.0 license](../../LICENSE) covers the project's own code. The following components retain their own notices and terms.

- [NVIDIA Cosmos](https://github.com/NVIDIA/cosmos-framework/tree/505041197b257b5bace2405415a3f3d5512fc94d) is installed separately for GPU workloads. The [compatibility helpers](../../src/pelican/nn/compat.py) load local processor assets and the video tokenizer's safetensors weights. We retain the [Cosmos license](Cosmos-LICENSE), [notice](Cosmos-NOTICE) and [attributions](Cosmos-ATTRIBUTIONS.md) for the runtime used by this project.
- The event-detection and sampling logic in [sampling.py](../../src/pelican/sampling.py) incorporates adaptations of FastWAM's critical-phase sampling rules. The [MIT notice](FastWAM.txt) is included.
- The XPolicyLab deployment configuration, policy interface and dependency pins were adapted from [the Unify adapter at 440b7ad](https://github.com/enjoy4/xpliocylab-pelican-unify/tree/440b7aded6ac858a21f1f4dae3e09e7e624c0105/XPolicyLab/policy/Unify). This package supplies its own model loader, observation history and training code. See the [upstream XPolicyLab license](https://github.com/enjoy4/xpliocylab-pelican-unify/blob/440b7aded6ac858a21f1f4dae3e09e7e624c0105/XPolicyLab/LICENSE).
- [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) provides the simulator and scoring method. This repository includes aggregate evaluation results. Obtain the simulator and demonstrations separately.

Model snapshots and their tokenizer and processor files are distributed independently. The software license does not grant rights to these assets or the RoboDojo demonstrations.
