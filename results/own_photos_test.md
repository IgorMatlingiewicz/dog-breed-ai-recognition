# Test całej aplikacji na własnym zestawie zdjęć

Ewaluacja w `metrics.md` sprawdza tylko model ras na zbiorze testowym. Ten test sprawdza **cały dwuetapowy pipeline aplikacji** (detektor psa EfficientNetB0 → model ras EfficientNetB3) na 30 zdjęciach spoza zbioru: popularne i rzadkie rasy, mieszańce, kilka psów na jednym zdjęciu oraz zdjęcia bez psa.

**Jak uruchomiono:** `python test_predict.py "dog photos/"` (ta sama funkcja `predict_dog_breed` co w `app.py`), domyślne progi `DOG_THRESHOLD=0.5` i `CONFIDENCE_THRESHOLD=0.5`, Python 3.11, TensorFlow na CPU (MacBook Air), 19.12.2026. Surowy wynik: [`test_predict_output.txt`](test_predict_output.txt), tabela do analizy: [`own_photos_test.csv`](own_photos_test.csv). Zdjęcia: folder [`dog photos/`](../dog%20photos/) (źródła i licencje na końcu).

**Oznaczenia:** ✅ aplikacja zachowała się poprawnie · ⚠️ aplikacja zgłosiła „rasa niepewna” tam, gdzie mogła podać rasę (zachowanie bezpieczne, ale niepełne) · ❌ aplikacja dała pewną, ale złą odpowiedź (zła rasa, rasa dla mieszańca albo brak psa, gdy pies jest).

## Podsumowanie

| Grupa | Zdjęć | ✅ | ⚠️ | ❌ |
|---|---|---|---|---|
| Popularne rasy | 10 | 7 | 1 | 2 |
| Rzadkie rasy | 6 | 3 | 2 | 1 |
| Mieszańce | 5 | 2 | 0 | 3 |
| Kilka psów na zdjęciu | 3 | 1 | 1 | 1 |
| Zdjęcia bez psa | 6 | 6 | 0 | 0 |
| **Razem** | **30** | **19** | **4** | **7** |

**Zdjęcia psów rasowych (16):** poprawna rasa na 1. miejscu w 11/16 (69%), w top-3 w 13/16 (81%). To bardzo blisko wyników ze zbioru testowego (top-1 66%, top-3 84%). Z 13 odpowiedzi „rasa rozpoznana” 10 było trafnych (77%; na zbiorze testowym 78%).

**Detektor psa:** wszystkie 6 zdjęć bez psa odrzucone (detektor 1–4%), w tym wilk i lis. Wśród 24 zdjęć z psem przepuścił 22, nie wykrył 2 (ciemny pies w cieniu oraz dwa szczeniaki, które ImageNet uznał za dingo).

## Wnioski

1. **Popularne rasy na wyraźnych zdjęciach są rozpoznawane bardzo pewnie** (owczarek niemiecki, beagle, border collie, pudel: 94–98%). Na tym zdjęciu beagle nie został pomylony z beagle harrierem.
2. **Pomyłki dotyczą par bardzo podobnych ras** i model jest wtedy *pewny* błędnej odpowiedzi: York → Australian Silky Terrier (97%), owczarek podhalański → Pyrenean Mountain Dog (85%), jamnik → Basset Hound (80%). Próg 50% nie chroni przed takimi błędami. Pomaga top-3: York był na 2. miejscu.
3. **Wyniki dla rzadkich ras pokrywają się z ewaluacją.** Gończy polski miał na teście 0% i był najczęściej mylony z Austrian Black and Tan Hound; tutaj jest identycznie. Owczarek podhalański miał na teście 20%.
4. **Mieszańce: działa połowicznie.** Gdy pies nie przypomina żadnej rasy, aplikacja zgłasza „rasa niepewna” (2/5). Gdy mieszaniec wygląda jak konkretna rasa, model podaje ją z pewnością 58–70%. Wynika to z ograniczenia opisanego w README: model zawsze wybiera jedną z 355 ras.
5. **Detektor psa dobrze odrzuca zdjęcia bez psa**, także zwierzęta podobne do psa (wilk 2%, lis 1%). Czasem odrzuca jednak prawdziwego psa. Szczeniaki zostały uznane za **dingo**, a klasa dingo (ImageNet 273) nie wchodzi do sumowanego zakresu 151–268. Dołączenie klas psowatych (np. dingo) do sumy mogłoby to poprawić, ale zwiększyłoby ryzyko przepuszczenia wilka czy lisa.
6. **Kilka psów na zdjęciu:** aplikacja nie rozdziela psów, tylko ocenia cały obraz. Przy trzech psach wskazała dominującą rasę (doberman, 2 z 3 psów); przy dwóch małych psach w wodzie poprawnie zgłosiła niepewność.

**Zastrzeżenie:** zdjęcia pochodzą z Wikimedia Commons, a zbiór treningowy (AtharvaTaras, Stanford Dogs) też był zbierany z internetu, więc nie da się wykluczyć, że któreś zdjęcie było w treningu. 30 zdjęć to mała próbka: wyniki pokazują typowe zachowania aplikacji, a nie precyzyjną dokładność.

## Wyniki dla każdego zdjęcia

### Popularne rasy

| Zdjęcie | Oczekiwane | Wynik aplikacji | Top-3 / detektor | Ocena | Komentarz |
|---|---|---|---|---|---|
| `01_labrador_retriever.jpg` | Labrador Retriever | Rasa rozpoznana | Labrador Retriever 52%, Saint Miguel Cattle Dog 15%, Italian Cane Corso 6% | ✅ | Poprawnie, choć pewność tuż nad progiem 50% (czekoladowe umaszczenie). |
| `02_golden_retriever.jpg` | Golden Retriever | Rasa niepewna | Kuvasz 12%, Golden Retriever 12%, Pyrenean Mastiff 11% | ⚠️ | Poprawna rasa w top-3. Zbliżenie samej głowy, model waha się między dużymi jasnymi psami. |
| `03_german_shepherd.jpg` | Owczarek niemiecki | Rasa rozpoznana | German Shepherd Dog 94%, German Hound 2%, German Spaniel 1% | ✅ |  |
| `04_beagle.jpg` | Beagle | Rasa rozpoznana | Beagle 98%, American Foxhound 1%, Beagle Harrier 0.3% | ✅ | Wyraźne zdjęcie: tym razem bez pomyłki beagle → beagle harrier. |
| `05_french_bulldog.jpg` | Buldog francuski | Rasa rozpoznana | French Bulldog 81%, Bulldog 9%, Boston Terrier 2% | ✅ |  |
| `06_siberian_husky.jpg` | Siberian Husky | Rasa rozpoznana | Siberian Husky 55%, Greenland Dog 30%, Akita 2% | ✅ | Druga podobna rasa północna z dużym udziałem. |
| `07_dachshund.jpg` | Jamnik | Rasa rozpoznana (błędnie) | Basset Hound 80%, Italian Sighthound 9%, Staffordshire Bull Terrier 3% | ❌ | Pewna pomyłka. Pies mały w kadrze, w szelkach, z ludźmi wokół; jamnika brak w top-3. |
| `08_border_collie.jpg` | Border Collie | Rasa rozpoznana | Border Collie 96%, Collie Rough 3%, Shetland Sheepdog 0% | ✅ |  |
| `09_poodle.jpg` | Pudel | Rasa rozpoznana | Poodle 95%, English Cocker Spaniel 1%, Bolognese 0% | ✅ |  |
| `10_yorkshire_terrier.jpg` | Yorkshire Terrier | Rasa rozpoznana (błędnie) | Australian Silky Terrier 97%, Yorkshire Terrier 1%, Briard 0% | ❌ | Pewna pomyłka na bardzo podobną rasę; poprawna rasa dopiero na 2. miejscu. |

### Rzadkie rasy

| Zdjęcie | Oczekiwane | Wynik aplikacji | Top-3 / detektor | Ocena | Komentarz |
|---|---|---|---|---|---|
| `11_polish_lowland_sheepdog.jpg` | Polski owczarek nizinny | Rasa rozpoznana | Polish Lowland Sheepdog 93%, Bearded Collie 2%, Dutch Schapendoes 2% | ✅ |  |
| `12_polish_hunting_dog.jpg` | Gończy polski | Rasa niepewna | Austrian Black and Tan Hound 28%, Black and Tan Coonhound 24%, Small Swiss Hound 6% | ⚠️ | Poprawnej rasy brak w top-3. Zgodne z ewaluacją: na teście 0% i ta sama najczęstsza pomyłka. |
| `13_polish_tatra_sheepdog.jpg` | Owczarek podhalański (szczenię) | Rasa rozpoznana (błędnie) | Pyrenean Mountain Dog 85%, Pyrenean Mastiff 6%, Slovakian Chuvach 3% | ❌ | Pewna pomyłka na bardzo podobną białą rasę pasterską; szczenię utrudnia zadanie. Na teście podhalański miał tylko 20%. |
| `14_xoloitzcuintle.jpg` | Xoloitzcuintle | Rasa rozpoznana | Xoloitzcuintle 95%, Peruvian Hairless Dog 3%, Chinese Crested Dog 0% | ✅ |  |
| `15_azawakh.jpg` | Azawakh | Rasa niepewna | Azawakh 41%, Sloughi 18%, Segugio Maremmano 10% | ⚠️ | Top-1 poprawny, ale pewność poniżej progu 50%. |
| `16_lagotto_romagnolo.jpg` | Lagotto Romagnolo | Rasa rozpoznana | Romagna Water Dog 93%, Spanish Water Dog 3%, Italian Pointing Dog 0% | ✅ | Romagna Water Dog to nazwa FCI rasy lagotto romagnolo. |

### Mieszańce

| Zdjęcie | Oczekiwane | Wynik aplikacji | Top-3 / detektor | Ocena | Komentarz |
|---|---|---|---|---|---|
| `17_mix_young_mixed_breed.jpg` | Pies (mieszaniec) → oczekiwane „rasa niepewna” | Rasa rozpoznana | German Shepherd Dog 58%, German Hound 13%, Kangal Shepherd Dog 2% | ❌ | Aplikacja podaje rasę, choć to mieszaniec. Pies wygląda jak mieszaniec owczarka, więc odpowiedź jest „rozsądna”, ale zbyt pewna. |
| `18_mix_mongrel.jpg` | Pies (mieszaniec) → oczekiwane „rasa niepewna” | Rasa niepewna | Portuguese Podengo 24%, Italian Rough-Haired Segugio 9%, German Spitz 6% | ✅ |  |
| `19_mix_labradoodle.jpg` | Labradoodle → oczekiwane „rasa niepewna” | Rasa niepewna | Pudelpointer 7%, Wirehaired Slovakian Pointer 6%, Chesapeake Bay Retriever 6% | ✅ | Labradoodle nie jest rasą FCI; bardzo niska pewność. |
| `20_mix_dalmatian_pointer.jpg` | Mieszaniec dalmatyńczyk × pointer → oczekiwane „rasa niepewna” | Rasa rozpoznana (błędnie) | Australian Stumpy Tail Cattle Dog 70%, Australian Cattle Dog 3%, Peruvian Hairless Dog 2% | ❌ | Pewnie podana rasa; cętkowane umaszczenie przypomina psy pasterskie z Australii. |
| `21_mix_street_dog_india.jpg` | Pies uliczny → oczekiwane „pies” | Brak psa | Detektor psa: 13%, ImageNet: American black bear | ❌ | Detektor nie znalazł psa: ciemny pies leżący w cieniu, słabo widoczny. |

### Kilka psów na zdjęciu

| Zdjęcie | Oczekiwane | Wynik aplikacji | Top-3 / detektor | Ocena | Komentarz |
|---|---|---|---|---|---|
| `22_multi_two_dogs_water.jpg` | Pies (2 psy, małe w kadrze) | Rasa niepewna | Lakeland Terrier 26%, Curly Coated Retriever 15%, Labrador Retriever 10% | ✅ | Psy wykryte; przy małych psach w kadrze poprawnie zgłoszona niepewność. |
| `23_multi_two_puppies.jpg` | Pies (2 bawiące się szczeniaki) | Brak psa | Detektor psa: 8%, ImageNet: dingo | ❌ | Detektor uznał zdjęcie za dingo, a klasa dingo nie należy do 118 klas psów ImageNet, które sumuje aplikacja. |
| `24_multi_three_dogs.jpg` | Pies (2 dobermany + biały owczarek szwajcarski) | Rasa niepewna | Dobermann 48%, Montenegrin Mountain Hound 16%, Peruvian Hairless Dog 6% | ⚠️ | Rozsądnie: dominuje doberman (2 z 3 psów), pewność tuż pod progiem. Wynik dotyczy całego zdjęcia, a nie każdego psa. |

### Zdjęcia bez psa

| Zdjęcie | Oczekiwane | Wynik aplikacji | Top-3 / detektor | Ocena | Komentarz |
|---|---|---|---|---|---|
| `25_not_dog_cat.jpg` | Brak psa (kot) | Brak psa | Detektor psa: 2%, ImageNet: Egyptian cat | ✅ |  |
| `26_not_dog_car.jpg` | Brak psa (samochód) | Brak psa | Detektor psa: 2%, ImageNet: minivan | ✅ |  |
| `27_not_dog_human.jpg` | Brak psa (ludzie) | Brak psa | Detektor psa: 3%, ImageNet: military uniform | ✅ |  |
| `28_not_dog_wolf.jpg` | Brak psa (wilk) | Brak psa | Detektor psa: 2%, ImageNet: timber wolf | ✅ | Wbrew obawom z README wilk nie przeszedł jako pies. |
| `29_not_dog_fox.jpg` | Brak psa (lis) | Brak psa | Detektor psa: 1%, ImageNet: kit fox | ✅ |  |
| `30_not_dog_teddy_bear.jpg` | Brak psa (pluszowy miś) | Brak psa | Detektor psa: 4%, ImageNet: teddy | ✅ |  |

## Źródła zdjęć

Wszystkie zdjęcia pochodzą z [Wikimedia Commons](https://commons.wikimedia.org) (miniatury o szerokości 800 px), na licencjach wymienionych niżej.

| Plik | Oryginał | Autor | Licencja |
|---|---|---|---|
| `01_labrador_retriever.jpg` | [Portrait of a labrador retriever.jpg](https://commons.wikimedia.org/wiki/File:Portrait_of_a_labrador_retriever.jpg) | Dktue | CC0 |
| `02_golden_retriever.jpg` | [Dülmen, Hausdülmen, Golden Retriever -- 2022 -- 5945.jpg](https://commons.wikimedia.org/wiki/File:D%C3%BClmen%2C_Hausd%C3%BClmen%2C_Golden_Retriever_--_2022_--_5945.jpg) | Dietmar Rabich | CC BY-SA 4.0 |
| `03_german_shepherd.jpg` | [German-shepherd-4040871920. (2).jpg](https://commons.wikimedia.org/wiki/File:German-shepherd-4040871920._%282%29.jpg) | Hans Kemperman, Pixabay | CC0 |
| `04_beagle.jpg` | [Beagle portrait Camry.jpg](https://commons.wikimedia.org/wiki/File:Beagle_portrait_Camry.jpg) | Ruth Ellison | CC BY 2.0 |
| `05_french_bulldog.jpg` | [French bulldog head, Josselin 02.jpg](https://commons.wikimedia.org/wiki/File:French_bulldog_head%2C_Josselin_02.jpg) | Tsaag Valren | CC BY-SA 4.0 |
| `06_siberian_husky.jpg` | [Siberian-husky-1291343 1920.jpg](https://commons.wikimedia.org/wiki/File:Siberian-husky-1291343_1920.jpg) | milanonegro (Pixabay) | CC0 |
| `07_dachshund.jpg` | [Dachshund Buda Texas Weiner Dog Races 2023.jpg](https://commons.wikimedia.org/wiki/File:Dachshund_Buda_Texas_Weiner_Dog_Races_2023.jpg) | Larry D. Moore | CC BY 4.0 |
| `08_border_collie.jpg` | [Border Collie 600.jpg](https://commons.wikimedia.org/wiki/File:Border_Collie_600.jpg) | zob. stronę pliku | CC BY-SA 3.0 |
| `09_poodle.jpg` | [Bell Poodle Dog 2021.jpg](https://commons.wikimedia.org/wiki/File:Bell_Poodle_Dog_2021.jpg) | Laliv g | CC BY-SA 4.0 |
| `10_yorkshire_terrier.jpg` | [Yorkshire terrier dog 03.jpg](https://commons.wikimedia.org/wiki/File:Yorkshire_terrier_dog_03.jpg) | Roxyuru | CC BY-SA 4.0 |
| `11_polish_lowland_sheepdog.jpg` | [Polski owczarek nizinny rybnik-kamien pl.jpg](https://commons.wikimedia.org/wiki/File:Polski_owczarek_nizinny_rybnik-kamien_pl.jpg) | Pleple2000 | CC BY-SA 4.0 |
| `12_polish_hunting_dog.jpg` | [Polish Hunting Dog.jpg](https://commons.wikimedia.org/wiki/File:Polish_Hunting_Dog.jpg) | Canarian | CC BY-SA 3.0 |
| `13_polish_tatra_sheepdog.jpg` | [Polish Tatra Sheepdog 001.jpg](https://commons.wikimedia.org/wiki/File:Polish_Tatra_Sheepdog_001.jpg) | Jacek Henryk Kamiński | CC BY-SA 4.0 |
| `14_xoloitzcuintle.jpg` | [Xoloitzcuintle sitting.jpg](https://commons.wikimedia.org/wiki/File:Xoloitzcuintle_sitting.jpg) | Micyaotl G.T. | CC BY 2.0 |
| `15_azawakh.jpg` | [Azawakh (Dog).jpg](https://commons.wikimedia.org/wiki/File:Azawakh_%28Dog%29.jpg) | zob. stronę pliku | CC BY-SA 3.0 |
| `16_lagotto_romagnolo.jpg` | [Lagotto Romagnolo.jpg](https://commons.wikimedia.org/wiki/File:Lagotto_Romagnolo.jpg) | zob. stronę pliku | CC BY-SA 3.0 |
| `17_mix_young_mixed_breed.jpg` | [Young mixed-breed dog (aka).jpg](https://commons.wikimedia.org/wiki/File:Young_mixed-breed_dog_%28aka%29.jpg) | André Karwath aka Aka | CC BY-SA 2.5 |
| `18_mix_mongrel.jpg` | [Mongrel dog.jpg](https://commons.wikimedia.org/wiki/File:Mongrel_dog.jpg) | Borteddd | CC BY-SA 4.0 |
| `19_mix_labradoodle.jpg` | [Labradoodle-Brown-Male-SideFace.jpg](https://commons.wikimedia.org/wiki/File:Labradoodle-Brown-Male-SideFace.jpg) | Anton Porsche | CC BY-SA 4.0 |
| `20_mix_dalmatian_pointer.jpg` | [Dalmapointer.jpg](https://commons.wikimedia.org/wiki/File:Dalmapointer.jpg) | Luis Esteban Aguilar | CC BY-SA 3.0 |
| `21_mix_street_dog_india.jpg` | [Street dog at the India Gate.jpg](https://commons.wikimedia.org/wiki/File:Street_dog_at_the_India_Gate.jpg) | grabka dot org from Guelph, Canada | CC BY 2.0 |
| `22_multi_two_dogs_water.jpg` | [Two dogs playing in the water.jpg](https://commons.wikimedia.org/wiki/File:Two_dogs_playing_in_the_water.jpg) | Mennoj | CC BY-SA 4.0 |
| `23_multi_two_puppies.jpg` | [Two puppies playing together one standing over the other at golden hour in Don Det Laos.jpg](https://commons.wikimedia.org/wiki/File:Two_puppies_playing_together_one_standing_over_the_other_at_golden_hour_in_Don_Det_Laos.jpg) | Basile Morin | CC BY-SA 4.0 |
| `24_multi_three_dogs.jpg` | [IMG Three muzzled dogs against the backdrop of the sea. Two Doberman and a White Swiss Shepherd.jpg](https://commons.wikimedia.org/wiki/File:IMG_Three_muzzled_dogs_against_the_backdrop_of_the_sea._Two_Doberman_and_a_White_Swiss_Shepherd.jpg) | Ruslan93605 | CC0 |
| `25_not_dog_cat.jpg` | [Domestic Cat Face Shot.jpg](https://commons.wikimedia.org/wiki/File:Domestic_Cat_Face_Shot.jpg) | Augustus Binu | CC BY-SA 3.0 |
| `26_not_dog_car.jpg` | [Golf R mk7 side view.jpg](https://commons.wikimedia.org/wiki/File:Golf_R_mk7_side_view.jpg) | Gogodance | CC BY-SA 4.0 |
| `27_not_dog_human.jpg` | [Smiling young man on Chicago el, South Side, 1978.jpg](https://commons.wikimedia.org/wiki/File:Smiling_young_man_on_Chicago_el%2C_South_Side%2C_1978.jpg) | Downtowngal | CC BY-SA 4.0 |
| `28_not_dog_wolf.jpg` | [Canis lupus lupus in Alpenzoo, Innsbruck.jpg](https://commons.wikimedia.org/wiki/File:Canis_lupus_lupus_in_Alpenzoo%2C_Innsbruck.jpg) | Wilfredo Rodríguez (Wilfredor) | CC0 |
| `29_not_dog_fox.jpg` | [Alaska Red Fox (Vulpes vulpes).jpg](https://commons.wikimedia.org/wiki/File:Alaska_Red_Fox_%28Vulpes_vulpes%29.jpg) | Gregory "Slobirdr" Smith | CC BY-SA 2.0 |
| `30_not_dog_teddy_bear.jpg` | [Teddy bear on the window sill 01.jpg](https://commons.wikimedia.org/wiki/File:Teddy_bear_on_the_window_sill_01.jpg) | Chenspec | CC BY-SA 4.0 |
