"""Detecção e classificação multi-label de discurso de ódio em português brasileiro.

Pipeline completo do experimento: preparação do corpus ToLD-BR, fine-tuning do
BERTimbau com cabeça sigmoidal por categoria, baselines, avaliação com intervalos
de confiança, explicações por token via SHAP e medidas de fidelidade.
"""
