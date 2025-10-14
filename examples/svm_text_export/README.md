# SVM text classifier — skops export

Run:
```
python examples/svm_text_export/train_export.py --dataset toy
echo -e "I liked it\nIt was awful" | python examples/svm_text_export/cli_predict.py --show-proba
```
