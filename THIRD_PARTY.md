# Third-party components

The root MIT license covers the project's original code. The following components retain their own licenses and notices; the MIT license does not replace them.

| Component | Files | License |
| --- | --- | --- |
| Symile preprocessing | `src/symile/` | [MIT](licenses/symile.txt) |
| TorchMultimodal fusion modules | `src/fusion/vendor/attention_fusion.py`, `concat_fusion.py` and shared imports | [BSD 3-Clause](licenses/torchmultimodal.txt) |
| RTDL tabular models | `src/fusion/vendor/rtdl_official.py` and shared imports | [Apache-2.0](licenses/rtdl_official.txt) |
| Ribeiro ECG model utilities | `src/fusion/vendor/ribeiro_official.py` and shared imports | [GPL-3.0](licenses/ribeiro_official.txt) |
| Lucide icon assets | Figure components in `assets/` | [ISC](licenses/lucide.txt) |
| CMF-SMD upstream components | `vendor/cmf/` | [MIT](vendor/cmf/LICENSE) |
| FastMoE reference components | `src/baselines/flexmoe/vendor/fastmoe/` | [Apache-2.0](src/baselines/flexmoe/vendor/fastmoe/LICENSE) |
| Flex-MoE upstream components | `src/baselines/flexmoe/vendor/Flex-MoE/` | MIT declared in the [upstream README](src/baselines/flexmoe/vendor/Flex-MoE/README.md); no standalone license file was supplied |

The [SimMLM](https://github.com/LezJ/SimMLM) adapter implements the study's frozen-feature task adaptation; no upstream SimMLM source files are redistributed. The CMF-SMD components originate from [medical-modality-dropout](https://github.com/omron-sinicx/medical-modality-dropout).

Clinical data are governed separately by the applicable PhysioNet terms. The supplied [Symile-MIMIC data license](licenses/symile_mimic_1_0_0.txt) is retained for reference; no clinical records are distributed here.
