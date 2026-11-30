# Data

The raw data is not committed (≈ 75 MB compressed). Download `train.tsv.7z` from the
[Mercari Price Suggestion Challenge data page](https://www.kaggle.com/competitions/mercari-price-suggestion-challenge/data)
(you need to accept the competition rules on Kaggle once) and put it in this folder.

| column | meaning |
|---|---|
| `name` | listing title |
| `item_condition_id` | 1 = new … 5 = poor |
| `category_name` | e.g. `Women/Tops & Blouses/Blouse` |
| `brand_name` | brand (42.7% missing) |
| `price` | listing price in USD (target) |
| `shipping` | 1 = seller pays (free shipping), 0 = buyer pays |
| `item_description` | free text |
