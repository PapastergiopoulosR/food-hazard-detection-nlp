#ΡΑΦΑΗΛ ΠΑΠΑΣΤΕΡΓΙΟΠΟΥΛΟΣ 5326
#ΘΕΜΙΣΤΟΚΛΗΣ ΜΠΛΙΟΥΜΗΣ 5115

import pandas as pd
import numpy as np
import time

from sklearn.feature_extraction.text import TfidfVectorizer #gia metaproph keimenou se TF-IDF
from sklearn.svm import LinearSVC #gia taksinomhsh ton TF-IDF xarakthrhstikon me grammiko SVM
from sklearn.metrics import f1_score

#pairnoume ton titlo,to text, thn xora kai to etos kai ta enonoume se ena keimeno, me bash auton ton 4 stoixeion to montelo ekpaideuetai kai kanei tis problepseis 
def pairno_titlo_text_xora_etos_os_keimeno(dedomena):
    titlos=dedomena["title"].fillna("").astype(str)
    country=dedomena["country"].fillna("").astype(str)
    year=dedomena["year"].fillna("").astype(str)
    text=dedomena["text"].fillna("").astype(str)
    keimeno=titlos+" "+text+" "+country+" "+year
    return keimeno

#upologizoume to score sto valid.csv. To product-category metrietai mono sta paradeigmata pou problepsame sosta to hazard-category
def upologizoume_st1_score(hazard_alhtheia,hazard_problepsh,product_alhtheia,product_problepsh):
    hazard_alhtheia=np.array(hazard_alhtheia)
    hazard_problepsh=np.array(hazard_problepsh)
    product_alhtheia=np.array(product_alhtheia)
    product_problepsh=np.array(product_problepsh)
    hazard_f1=f1_score(hazard_alhtheia,hazard_problepsh,average="macro",zero_division=0)
    sosto_hazard=[]

    #kratame mono tis grammes opou to hazard problepthke sosta
    for i in range(len(hazard_alhtheia)):
        if hazard_alhtheia[i]==hazard_problepsh[i]:
            sosto_hazard.append(True)
        else:
            sosto_hazard.append(False)
    sosto_hazard=np.array(sosto_hazard)

    if sosto_hazard.sum()==0:
        product_f1=0.0
    else:
        product_f1=f1_score(product_alhtheia[sosto_hazard],product_problepsh[sosto_hazard],average="macro",zero_division=0)

    teliko_score=(hazard_f1+product_f1)/2
    return teliko_score,hazard_f1,product_f1

#ftiaxnoume to arxeio submission, krataei ta id tou test kai prosthetei tis problepseis gia hazard-category kai product-category
def ftiaxnoume_submission(test_dedomena,hazard_problepseis,product_problepseis,onoma_arxeiou):
    submission=pd.DataFrame()
    submission["id"]=test_dedomena["id"]
    submission["hazard-category"]=hazard_problepseis
    submission["product-category"]=product_problepseis
    submission.to_csv(onoma_arxeiou,index=False)

#diabazoume ta 3 arxeia tou kaggle
train_dedomena=pd.read_csv("train.csv")
valid_dedomena=pd.read_csv("valid.csv")
test_dedomena=pd.read_csv("test.csv")

#pairnoume ta keimena pou tha dothoun sto montelo kai xrhsimopoioume ton titlo,to text,to etos kai thn xora
keimena_train=pairno_titlo_text_xora_etos_os_keimeno(train_dedomena)
keimena_valid=pairno_titlo_text_xora_etos_os_keimeno(valid_dedomena)
keimena_test=pairno_titlo_text_xora_etos_os_keimeno(test_dedomena)

#kratame ta pragmatika labels apo train kai valid
hazard_train=train_dedomena["hazard-category"]
product_train=train_dedomena["product-category"]
hazard_valid=valid_dedomena["hazard-category"]
product_valid=valid_dedomena["product-category"]

arxh_tfidf=time.time()

#ftiaxnoume ton TF-IDF vectorizer, afairoume kai kapoia stop-words apo to keimeno kai epeita metatrepoume tous titlous,texts,xores kai etoi apo keimeno se arithmitika xarakthristhka.Epishs exoume 50k features kai min_df=3 apo 2 oste na kratame ligotera features
tfidf=TfidfVectorizer(lowercase=True,stop_words="english",ngram_range=(1,2),min_df=3,max_features=50000,sublinear_tf=True)

#ekpaideuoume to TF-IDF mono sta train keimena kai metatrepoume valid kai test me to idio leksilogio tou train
tfidf_train=tfidf.fit_transform(keimena_train)
tfidf_valid=tfidf.transform(keimena_valid)
tfidf_test=tfidf.transform(keimena_test)

telos_tfidf=time.time()

#ftiaxnoume ena montelo gia to hazard-category
montelo_hazard=LinearSVC(C=5.0,class_weight="balanced",max_iter=5000)

#ftiaxnoume montelo gia to product-category
montelo_product=LinearSVC(C=5.0,class_weight="balanced",max_iter=5000)

arxh_ekpaideushs=time.time()

#ekpaideuoume ta duo montela sta TF-IDF xarakthristika tou train
montelo_hazard.fit(tfidf_train,hazard_train)
montelo_product.fit(tfidf_train,product_train)

telos_ekpaideushs=time.time()

hazard_valid_problepseis=montelo_hazard.predict(tfidf_valid)
product_valid_problepseis=montelo_product.predict(tfidf_valid)

teliko_score,hazard_f1,product_f1=upologizoume_st1_score(hazard_valid,hazard_valid_problepseis,product_valid,product_valid_problepseis)

print("VALID RESULTS")
print("Hazard macro-F1:",hazard_f1)
print("Product macro-F1 only when hazard is correct:", product_f1)
print("Final ST1-style score:", teliko_score)
print("TF-IDF time:",telos_tfidf-arxh_tfidf)
print("Training time:",telos_ekpaideushs-arxh_ekpaideushs)

hazard_test_provlepseis = montelo_hazard.predict(tfidf_test)
product_test_provlepseis = montelo_product.predict(tfidf_test)

ftiaxnoume_submission(test_dedomena,hazard_test_provlepseis,product_test_provlepseis,"submission_baseline4_10.csv")
print("Created file: submission_baseline4_10.csv")