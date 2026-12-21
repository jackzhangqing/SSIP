# Figure index

This index covers the diagrams shown in the README. The first column follows the manuscript. The filenames retain their original repository numbering.

| Manuscript figure | Image | Source file | Interpretation or reproducibility |
| ---: | --- | --- | --- |
| 1 | [Study workflow](figures/01-workflow.png) | `Figure0-SSIP_Motivation_Workflow.png` | Overview of acquisition, processing and interpretation |
| 2 | [Synthetic training examples](figures/02-synthetic-records.png) | `Figure1_Horizontal.png` | Conceptual example of the 16 possible label combinations |
| 4 | [Feature-token Transformer](figures/03-feature-token-transformer.png) | `Figure3-1.png` | Example scores for a joint Trend and Spike prediction |

## File integrity

[checksums.sha256](checksums.sha256) lists the figures, normalization statistics, synthetic samples and CSV tables. Each entry contains a SHA-256 digest and a repository-relative path. Text tables use LF line endings. From the project root, run the following with Python 3.

```sh
python docs/verify_files.py
```
