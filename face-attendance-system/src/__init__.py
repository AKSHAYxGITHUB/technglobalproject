"""Face recognition attendance system.

Pipeline: YuNet face detection -> SFace 128-d embeddings -> SVM/KNN
classifier -> SQLite attendance log. See README.md for usage.
"""
