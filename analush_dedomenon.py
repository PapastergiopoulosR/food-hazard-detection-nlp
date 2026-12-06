#ΡΑΦΑΗΛ ΠΑΠΑΣΤΕΡΓΙΟΠΟΥΛΟΣ 5326
#ΘΕΜΙΣΤΟΚΛΗΣ ΜΠΛΙΟΥΜΗΣ 5115

import pandas as pd


#emfanizei basikes plhrofories gia ena csv arxeio
#deixnei grammes, sthles kai an uparxoun kena stoixeia
def emfanizoume_basika_stoixeia(onoma, dedomena):
    print("\n==============================")
    print(onoma)
    print("==============================")

    print("Grammes kai sthles:", dedomena.shape)
    print("\nSthles:")
    print(dedomena.columns.tolist())

    print("\nKenes times ana sthlh:")
    print(dedomena.isna().sum())


#emfanizei poses fores emfanizetai kathe kathgoria
#mas voitha na doume an uparxei class imbalance sta labels
def emfanizoume_katanomh_kathgorion(dedomena, sthlh):
    print("\n==============================")
    print("Katanomh gia:", sthlh)
    print("==============================")

    print(dedomena[sthlh].value_counts())
    print("\nPososta:")
    print((dedomena[sthlh].value_counts(normalize=True) * 100).round(2))


#upologizei to mhkos twn keimenwn se lekseis
#to kanoume gia na doume an to title kai to text einai mikra h megala
def prostheto_mhkos_keimenou(dedomena):
    dedomena["title_length"] = dedomena["title"].fillna("").astype(str).apply(lambda x: len(x.split()))
    dedomena["text_length"] = dedomena["text"].fillna("").astype(str).apply(lambda x: len(x.split()))
    return dedomena


#emfanizei statisika gia to mhkos title kai text
#etsi katalavainoume posh plhroforia periexoun ta keimena
def emfanizoume_mhkos_keimenon(onoma, dedomena):
    print("\n==============================")
    print("mhkos keimenon:", onoma)
    print("==============================")

    print("\nTitle length:")
    print(dedomena["title_length"].describe())

    print("\nText length:")
    print(dedomena["text_length"].describe())


#emfanizei tis pio sixnes xwres
#auto mas deixnei apo pou erxontai perissoteres eggrafes
def emfanizoume_suxnes_xores(dedomena):
    print("\n==============================")
    print("Pio syxnes xwres sto train")
    print("==============================")

    print(dedomena["country"].value_counts().head(15))


#diavazoume ta arxeia
train_dedomena = pd.read_csv("train.csv")
valid_dedomena = pd.read_csv("valid.csv")
test_dedomena = pd.read_csv("test.csv")

#basika stoixeia gia train, valid kai test
emfanizoume_basika_stoixeia("TRAIN", train_dedomena)
emfanizoume_basika_stoixeia("VALID", valid_dedomena)
emfanizoume_basika_stoixeia("TEST", test_dedomena)

#katanomes twn labels sto train
emfanizoume_katanomh_kathgorion(train_dedomena, "hazard-category")
emfanizoume_katanomh_kathgorion(train_dedomena, "product-category")

#poses diaforetikes kathgories exoume
print("\nDiaforetikes hazard-category sto train:", train_dedomena["hazard-category"].nunique())
print("Diaforetikes product-category sto train:", train_dedomena["product-category"].nunique())

#mhkos title kai text
train_dedomena = prostheto_mhkos_keimenou(train_dedomena)
valid_dedomena = prostheto_mhkos_keimenou(valid_dedomena)
test_dedomena = prostheto_mhkos_keimenou(test_dedomena)

emfanizoume_mhkos_keimenon("TRAIN", train_dedomena)
emfanizoume_mhkos_keimenon("VALID", valid_dedomena)
emfanizoume_mhkos_keimenon("TEST", test_dedomena)

#xores
emfanizoume_suxnes_xores(train_dedomena)