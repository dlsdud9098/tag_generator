from transformers import BertModel, DistilBertModel
import pandas as pd

bert_model = BertModel.from_pretrained('monologg/kobert')
distilbert_model = DistilBertModel.from_pretrained('monologg/distilkobert')

