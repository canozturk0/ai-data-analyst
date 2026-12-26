# Olist Sales Performance | SQL + Power BI

## Business question

Why did delivered merchandise sales change from July to August 2018, and which categories warrant review first?

August sales totaled **R$838,576.64**, down **R$29,376.82 (-3.38%)** from July. Delivered orders rose from 6,159 to 6,351 (+3.12%), while average merchandise value per order fell from R$140.92 to R$132.04 (-6.31%). **Watches & Gifts was the largest negative category contributor at R$25,397.73 below July**, with gains in categories such as Health & Beauty partially offsetting the decline.

Start the review with Watches & Gifts, then Garden Tools. Check SKU volumes, selling prices and product mix before choosing an intervention. The category decomposition identifies where the change occurred. It does not establish why individual products moved.

## Open the dashboard

Extract the complete project and open **Olist.pbip** in a current Power BI Desktop for Windows. Keep the report and semantic model directories beside it. If Desktop opens the model without loaded rows, select **Refresh**. The dashboard tables are embedded in the model's Power Query expressions and require no credentials or local source paths. The project uses the PBIR report and TMSL model formats. A static preview is included for readers without Desktop.

## Reproduce the SQL

1. Download the four source CSVs listed in `rebuild.py` from the [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).
2. Run `python rebuild.py /path/to/extracted-csvs`.
3. Run `python build_powerbi.py` to regenerate the model and report.

SQLite computes merchandise value from item prices in integer centavos. Scope is delivered orders grouped by purchase month, January 2017 to August 2018. Freight, payments and margin are outside this measure. September and October 2018 are excluded because the dataset has no delivered orders purchased in those months. Overall orders are distinct order IDs. Category totals use line items so orders spanning categories do not double-count sales. Missing category names remain in an Uncategorized bucket. Category codes without translations retain their source names. The dashboard comparison is July vs. August 2018.

## Data credit

Olist and collaborators, *Brazilian E-Commerce Public Dataset by Olist* (Kaggle), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This noncommercial portfolio project redistributes derived aggregate tables under the same terms. No raw customer records are included. The raw source tables were retrieved from the [public mirror](https://github.com/spdrio/Brazilian-E-Commerce-Public-Dataset-by-Olist/tree/master/files).
