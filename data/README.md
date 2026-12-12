# Data

The dataset is **not** stored in the repository (150 MB unpacked, Kaggle licence). Put the file here:

```
data/raw/creditcard.csv.zip      (or data/raw/creditcard.csv)
```

Source: *Credit Card Fraud Detection*, Machine Learning Group – ULB and Worldline,
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (Dal Pozzolo et al., 2015).

Expected SHA-256 of `creditcard.csv.zip`:
`d9ade8e5a6c7b39cf3afef2de0fc10ecf9337c2cebdc6cc59a54b1d9dce007cc`

`fraud.data.load()` checks this hash, removes the 1,081 exact duplicate rows, sorts by time and adds the derived
columns `hour`, `log_amount`, `amount_band` and `night`. The raw file is never modified.

The data are public and anonymised: `V1`–`V28` are principal components of confidential original features; there
are no names, card numbers or demographic attributes.

`tests/fixtures/sample_transactions.csv` holds six rows of the same public dataset, so that the tests and CI run
without the full file.
