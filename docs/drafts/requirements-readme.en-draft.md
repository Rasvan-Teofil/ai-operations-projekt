<!-- English draft of requirements/README.md, origin/main d87f370. Translate in place on main after Teo/Nick OK. -->

# Python Environments

`../requirements.txt` is the shared entry point. The five original
additional files were moved here without byte changes:

- `requirements-cuda.txt`: separate CUDA Torch installation on the tower.
- `requirements-evaluation.txt`: translation/benchmark extras, without Torch.
- `requirements-local-llm.txt`: local LLM/report environment, includes evaluation.
- `requirements-llm-adaptation.txt`: PEFT, Accelerate and resource measurement.
- `requirements-lock.txt`: recorded tower environment; not a platform-independent lock.

From the repository root:

```bash
python -m pip install -r requirements/requirements-cuda.txt
python -m pip install -r requirements.txt -r requirements/requirements-local-llm.txt -r requirements/requirements-llm-adaptation.txt
```

Do not routinely reinstall an existing working environment.
CI uses the CPU wheel variant separately; it does not replace the tower environment.
Some old archive commands still use the former root paths.
