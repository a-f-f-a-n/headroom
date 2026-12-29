# Public traffic sample

The derived file `transfer.csv` is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribution and sources follow.

* Microsoft Azure, [Azure LLM inference trace 2023](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md), Splitwise (ISCA 2024). Use conversation records 601–1200 to avoid the 600 earlier examples.
* Yuxin Wang and colleagues, [BurstGPT](https://github.com/HPMLL/BurstGPT) ([paper](https://arxiv.org/abs/2401.17644), [license](https://github.com/HPMLL/BurstGPT/blob/main/LICENSE)). Use the first 600 records with positive prompt and response lengths, ending at record 645. Excluding zero-length responses means this is a success-conditioned length distribution. It cannot reproduce source failure rates.

We keep one-based source row numbers, input and output lengths, and elapsed seconds from the first retained arrival. We remove other fields. These traces have no prompt text or reasoning labels. Do not infer client identity, quality or reasoning fairness from them. Windows are adjacent, not independent customers.

To regenerate, download [Azure conversation CSV](https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv) and [BurstGPT CSV](https://raw.githubusercontent.com/HPMLL/BurstGPT/main/data/BurstGPT_1.csv) and run `python -m benchmarks.simulation.transfer --extract AzureLLMInferenceTrace_conv.csv BurstGPT_1.csv` from the repository root. The derived file SHA-256 is `db9db71dbad0bdc173af3b172834e13322009b47b7e7fb4ba4c003fa47dbd03c`. If upstream data changes, use the committed sample.
