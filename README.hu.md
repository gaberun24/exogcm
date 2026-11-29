# ExoGCM

Háromdimenziós éghajlatmodell kőzetbolygókhoz, amit a böngészőből lehet vezetni: választasz
egy csillagot, összeraksz egy bolygót, kikevered a légkörét tetszőleges gázokból, megnyomod a
Start gombot, és nézed, ahogy kialakulnak a szelek, a felhők, a jégsapkák és a
tengeráramlások. NVIDIA videokártyán gyorsan fut, sima processzoron lassabban.

![Egy Föld-futás szelei és tengeráramlásai forgó gömbön](docs/img/globe.webp)

> **Kísérleti előzetes (0.1 alfa).** A modell teljes éghajlatokat futtat, a részeit ismert
> válaszokhoz mérő tesztek ellenőrzik, de más éghajlatmodellekkel egyelőre csak két teljes
> esetet vetettünk össze. A számai első becslések, nem közölt eredmények. A hibajelentés
> éppen az, amire ez az előzetes való: [Hibajelentés](#hibajelentés).

Az ExoGCM a PlaSim / ExoPlaSim éghajlatmodell (Fortran) átirata videokártyára, kibővítve:
tetszőleges összetételű légkör, a felszínre kifagyó gáz (CO₂-dér), sávonként számolt
sugárzás valódi elnyelési adatokból, áramló óceán, tengeri gleccserek, domborzatgenerátor.

A felület angol nyelvű. A részletes leírás angolul: [README.md](README.md). Ez a magyar
változat a telepítést és az első lépéseket adja ugyanazzal a tartalommal, rövidebben.

## Mi ez, és mi nem

**Ez** egy általános légkörzési modell: a mozgó légkör egyenleteit oldja meg az egész gömbön,
napfénnyel, hősugárzással, felhőkkel, esővel és hóval, talajjal, tengeri jéggel és óceánnal.
A bolygót 2048–32 768 légoszlopra osztja, mindegyikben legalább 10 réteggel, és éveken át
lépteti az időben.

**Nem** időjárás-előrejelzés, nem a földi klímaváltozás modellje, nem gázóriásokhoz való, és
nem számol kémiát: a beállított gázkeverék az marad, ami (kivéve az egy kifagyó gázt és a
vizet).

## Elfut-e a gépemen?

| A géped | Fut-e? | Melyik úton |
|---|---|---|
| **Windows 10/11, NVIDIA kártyával** (RTX 2000-es sorozat vagy újabb) | **Igen, teljes sebességgel.** Kipróbálva RTX 4070-en (12 GB) és RTX 3060-on. | A út (Docker) |
| **Linux, NVIDIA kártyával** | Igen, teljes sebességgel. Csak Dockerben és WSL2 alatt próbáltuk. | A vagy C út |
| **Apple Silicon Mac** (M1 vagy újabb) | **Igen, processzoron.** M1-en kipróbálva. Az egyszerű (szürke) sugárzás a legkisebb felbontáson kényelmes, a sávos sugárzás sokkal lassabb, mint videokártyán. | B út (Python) |
| Windows vagy Linux **NVIDIA kártya nélkül** | Processzoron futnia kell, mint a Macen. **Nem próbáltuk.** | B út |
| Intel processzoros Mac | **Nem próbáltuk.** Az újabb JAX lehet, hogy fel sem települ rá. | B út |
| AMD vagy Intel videokártya | A kártyát **nem használja** (a JAX nem támogatja): processzoron fut. | B út |
| A Mac grafikus chipje (Metal) | **Nem használja.** A JAX Metal-változatából hiányzik, ami a modellnek kell. | – |
| NVIDIA kártya Windowson **Docker és WSL2 nélkül** | **Nem megy.** A JAX videokártyás változata csak Linuxra létezik; ezt a Linuxot adja a Docker Desktop. | A út |

Ami még kell:

- **Lemez:** a Python-úthoz 0,5 GB, a Docker-képhez kb. 10 GB (a nagy része az NVIDIA
  könyvtárai); a választható adatok 0–2,2 GB.
- **Memória:** 8 GB RAM elég. Videokártyán a két kisebb felbontás (T21, T42) keveset kér; a
  legnagyobbat (T85) sávos sugárzással 12 GB-os kártyán futtattuk, kisebben nem próbáltuk.
- **Python 3.11 vagy újabb** a Python-úthoz (3.12-vel próbálva). A Docker hozza a sajátját.
- Böngésző. Semmi nem megy ki a gépedről: az oldalt a saját gépeden futó program adja.

## Telepítés

> **Készül az egyszerűbb indítás.** Dolgozunk egy egykattintásos indítón (letöltés, dupla
> kattintás, terminál nélkül) Windowsra és Macre. Amíg nincs kész, NVIDIA kártyához a Docker
> (A út) való, a B út pedig bármilyen processzoron futtatja a modellt.

### A út: Windows vagy Linux, NVIDIA kártyával (Docker)

Játékra való PC-hez ez az út. A Docker egy kis Linuxot futtat, abban működik a JAX
videokártyás változata; Pythont nem kell telepítened.

1. **Frissítsd az NVIDIA-illesztőprogramot** (NVIDIA app vagy nvidia.com).
2. **Telepítsd a [Docker Desktopot](https://www.docker.com/products/docker-desktop/).**
   Windowson maradjon bejelölve a „Use WSL 2”; ha kéri, indítsd újra a gépet. Indítsd el a
   Docker Desktopot, és várd meg, amíg azt írja, fut.
3. **Nézd meg, látja-e a Docker a kártyát.** Nyiss egy terminált (Windowson PowerShellt):

   ```
   docker run --rm --gpus all ubuntu nvidia-smi
   ```

   Egy táblázatot kell kapnod a kártyád nevével. Ha hibát ír, lásd lent:
   [Ha valami nem megy](#ha-valami-nem-megy).
4. **Töltsd le az ExoGCM-t.** [Gittel](https://git-scm.com/downloads):

   ```
   git clone https://github.com/gaberun24/exogcm.git
   cd exogcm
   ```

   Git nélkül: a GitHub-oldalon **Code → Download ZIP**, csomagold ki, és nyiss terminált a
   kicsomagolt mappában.
5. **Építsd meg és indítsd el:**

   ```
   docker compose up -d --build
   ```

   Első alkalommal több GB-ot tölt le, 5–15 perc. Később másodpercek alatt indul.
6. **Nyisd meg a böngészőben: <http://localhost:8050>**

A mindennapokban:

| | |
|---|---|
| leállítás | `docker compose down` |
| újraindítás | `docker compose up -d` |
| mit ír a szerver | `docker compose logs -f` |
| frissítés a legújabb változatra | `git pull`, majd `docker compose restart` |

A futásaid, a letöltött adatok és a saját előbeállításaid sima mappák (`runs`, `data`) az
`exogcm` mappán belül; a frissítést és az újraépítést túlélik.

### B út: bármilyen gép, csak Python (videokártya nem kell)

1. **Telepíts Python 3.11-et vagy újabbat**, ha nincs ([python.org](https://www.python.org/downloads/);
   Macen `brew install python@3.12` is jó). Ellenőrzés: `python3 --version`
   (Windowson `py --version`).
2. **Töltsd le az ExoGCM-t** (az A út 4. lépése), és nyiss terminált a mappájában.
3. **Adj neki saját helyet, és telepítsd** (a „virtuális környezet” külön tartja a többi
   Python-programodtól):

   macOS és Linux:

   ```
   python3 -m venv .venv
   .venv/bin/pip install -e .
   ```

   Windows (PowerShell):

   ```
   py -m venv .venv
   .venv\Scripts\pip install -e .
   ```

   Kb. 0,4 GB-ot tölt le, egy perc.
4. **Indítsd el:**

   ```
   .venv/bin/exogcm
   ```

   (Windowson: `.venv\Scripts\exogcm`.) A terminál kiírja a címet, az adatmappát és azt,
   talált-e videokártyát; a böngésző magától megnyitja a <http://localhost:8050> oldalt. A
   terminált hagyd nyitva, amíg dolgozol; a programot a Ctrl+C állítja le.

Frissítés később: `git pull` (újratelepíteni nem kell).

### C út: Linux NVIDIA kártyával, Docker nélkül

Mint a B út, de a JAX videokártyás változatával:

```
python3 -m venv .venv
.venv/bin/pip install -e ".[gpu]"
.venv/bin/exogcm
```

Az induló sorok között ennek kell állnia: `computing on: GPU`. Windowson WSL2 alatt (Ubuntu
a Microsoft Store-ból) ugyanígy megy.

## Az első futás, lépésről lépésre

Ehhez semmit nem kell letölteni.

1. A **Setup** fülön, a *Start from a preset* résznél válaszd az **Earth-like aquaplanet
   (water cycle)** előbeállítást, és nyomd meg a **Load preset** gombot. Minden mező kitöltődik.
2. Nézd meg jobb oldalt a **What to expect** panelt: mennyi fényt kap a bolygó, milyen meleg
   lenne levegő nélkül, és egy becslés arról, mit tesz hozzá ez a légkör. Ezt pár másodperc
   alatt kiszámolja, még futás előtt.
3. Nyomd meg a **Start run** gombot (a jobb oszlop alján). Az oldal átvált a **Run monitor**
   fülre.
4. Először *compiling* áll ott: a modell most fordul le a processzorodra vagy a
   videokártyádra. 10–60 másodperc, bolygófajtánként egyszer.
5. Utána megindulnak a görbék: átlagos felszíni hőmérséklet, a bolygó energiamérlege, szelek,
   felhők, eső. Ennek az előbeállításnak a 60 napja laptop-processzoron kb. két perc,
   videokártyán jóval egy perc alatt megvan.
6. Nyisd meg a **Results** fület: minden mennyiség térképe minden elmentett időpontban,
   csúszkával és lejátszással, és a **Flow** nézet, ahol csíkok követik a szelet és a
   tengeráramlást (forgatható gömbön is).

Ezután próbáld ki az **Earth with continents** előbeállítást (ehhez kell az első, 4 MB-os
adatkészlet, lásd lent), vagy a **Planet** fülön csinálj saját világot.

## A választható adatok

Maga a modell benne van a csomagban. Néhány fájlt egyszer kell letölteni, ha arra van
szükséged, amire való:

| Adatkészlet | Méret | Mire való | Mi van nélküle |
|---|---|---|---|
| A Föld kontinensei és hegyei | 4 MB | az *Earth with continents* előbeállítás | az az előbeállítás nem indul |
| A CO₂ és a vízgőz elnyelési táblái | 2 × 389 MB | **sávos sugárzás**: a gázok valódi elnyelése sávonként | a sávos sugárzás nem indul ilyen gázokkal; **a szürke sugárzás megy** |
| Ütközés keltette elnyelés | 29 MB | sávos sugárzás | mint fent |
| A vízgőz kontinuuma | 0,1 MB | sávos sugárzás vízkörforgással | mint fent |
| A CH₄, az NH₃ és a CO táblái | 3 × 389 MB | sávos sugárzás ezekkel a gázokkal | csak ezeket a gázokat érinti |
| Hidrogén- és héliumpárok | 172 MB | sávos sugárzás H₂/He légkörben | csak az ilyen légkört érinti |

**A könnyű út:** a Setup fülön a **Data** kártya minden készletet felsorol egy Download
gombbal, és egy gomb letölt mindent, ami a beépített előbeállításokhoz kell (0,8 GB). A
letöltés állása a kártyán látszik, közben dolgozhatsz tovább.

**Terminálból** (Dockerben tedd elé: `docker compose exec exogcm`; a B úton
`.venv/bin/python`):

```
python -m exogcm.fetch            mi van meg és mi hiányzik
python -m exogcm.fetch basic      minden, ami a beépített előbeállításokhoz kell (0,8 GB)
python -m exogcm.fetch all        minden készlet (2,2 GB)
```

Ha egy futáshoz hiányzik valami, az oldal megmondja, melyik készlet, és a Start gomb addig
nem él. (Sávos sugárzás a gáz táblája nélkül szó nélkül átlátszó légkört számolna; az oldal
ezt nem engedi.)

*Szürke vagy sávos sugárzás?* A **szürke** a levegőt egyetlen elnyelőnek veszi, aminek az
erősségét te adod meg: gyors, a légkörzés megértéséhez jó, de az üvegházhatás az, amit
beírtál. A **sávos** a te gázkeveréked elnyelését számolja ki mérési adatokból, sávonként:
ebből derül ki, mennyire tartja melegen a bolygót az adott légkör. Többszörös számítási
időbe kerül.

## Az előbeállítások

| Előbeállítás | Kell-e adat? | Mit mutat |
|---|---|---|
| Mars (CO2 freeze-out) | nem | Vékony CO₂-légkör, ami a téli sarkra fagy, és tavasszal visszajön: az egész bolygó légnyomása lélegzik az évszakokkal. Szürke sugárzás. |
| Earth-like, dry | nem | A legegyszerűbb teljes bolygó: futóáramlások és viharok víz nélkül. |
| Tidally locked CO2 world (collapse test) | nem | Az egyik oldal mindig a csillag felé néz. Kifagy-e a légkör az éjszakai oldalon? |
| Earth-like aquaplanet (water cycle) | nem | Óceánnal borított bolygó: párolgás, felhők, esőövek, tengeri jég a sarkokon. |
| Earth with continents | 4 MB | Ugyanez a Föld szárazföldjeivel, hegyeivel, talajjal, hóval és egyszerű óceánnal. |
| Mars with band radiation | CO₂-tábla, CIA | A Mars a CO₂ valódi elnyelésével. |
| TRAPPIST-1e, THAI Ben 1 | CO₂-tábla, CIA | Egy vörös törpe száraz, kötött forgású bolygója a THAI modell-összehasonlítás előírásai szerint (Fauchez és mtsai 2020). |
| TRAPPIST-1e, THAI Hab 1 | CO₂- és H₂O-tábla, CIA, kontinuum | Ugyanez a bolygó óceánnal borítva: „szemgolyó”, a csillag alatt nyílt vízzel, máshol jéggel. |
| Held-Suarez (dynamics test) | nem | Szabványos beállítás az áramlási mag próbájához. |

Az előbeállítás kitölti az űrlapot; indítás előtt bármit átírhatsz. A **Save as my preset**
név alatt elmenti a saját beállításaidat (★ jelzi őket), a **Load the settings of this run**
visszahozza bármelyik korábbi futás beállításait.

## Saját bolygó

![A domborzat követi a csúszkákat](docs/img/terrain.gif)

![A Planet fül](docs/img/planet.jpg)

A **Planet** fül adja a testet:

- *The body*: tömeg és vasmag-arány; ebből következik a sugár, a gravitáció és a szökési
  sebesség egy szokásos kőzetbolygóra.
- *Heat from the inside*: belső hő a bolygó korából (radioaktív bomlás), kötött forgású,
  elnyúlt pályán az árapályból is. Egy gomb átküldi a Setupba geotermikus hőáramként.
- *Terrain*: csúszkák a lemezek számára, az óceáni kéreg arányára, a lemezsebességre, a
  hegyek kopottságára, a vulkánokra, a kráterekre, a folyók eróziójára. A magasságok a
  gravitációt követik (kisebb gravitáció, magasabb hegyek). A térkép pár másodperc alatt
  követi a csúszkákat; **Save as a surface map**, aztán **Use in Setup**.

A **Setup** fül adja a többit: csillag (előbeállítások vagy csúszkák; a távolság adja a fényt
és Kepler törvényével az év hosszát), légkör (nyomás, gázok csúszkákkal, amelyek összege
mindig 100%; a vízkörforgás bekapcsolása hozza magával, ami a vízhez kell), felszíni térkép
tengerszint-csúszkával, óceán (álló vízréteg, szél hajtotta kétrétegű, vagy áramló óceán), és
jobb oldalt a *What to expect* panel, ami gépelés közben újraszámol, és köznyelven figyelmeztet,
ha a beállítások ellentmondanak egymásnak.

Felbontás: T21 (64 × 32 oszlop, földméretű bolygón kb. 600 km), T42, T63, T85 (256 × 128, kb.
150 km). Kezdd alacsonyan: minden lépcső kb. tízszer annyiba kerül.

## Mennyi ideig tart egy futás?

Mérve, a legkisebb felbontáson (T21), mindennel, ami az előbeállításban be van kapcsolva. A
fordítás (10–60 s) ehhez jön, bolygófajtánként egyszer.

| Futás | NVIDIA RTX 4070 | Apple M1 (processzor) |
|---|---|---|
| Vízbolygó (aquaplanet), 60 nap | 40 s | 1,5 perc |
| Föld kontinensekkel, egy év | 1 perc | 7 perc |
| Mars, egy marsi év, szürke sugárzás | 1 perc | 6 perc |
| Mars, egy marsi év, sávos sugárzás | 13 perc | órák (nem mértük) |
| TRAPPIST-1e THAI Ben 1, 150 keringés, sávos sugárzás | 5,5 perc | nem mértük |
| TRAPPIST-1e THAI Hab 1, 300 keringés, sávos sugárzás (egyensúlyig: 1500 keringés) | kb. 15 perc (70 perc) | nem mértük |

Egy videokártyán két futás egyszerre nagyon lelassítja egymást: egymás után indítsd őket.

## Mi nincs a modellben

Ha ezek közül valami számít a bolygódnál, az eredmény abban a tekintetben megbízhatatlan.

- A csillag feketetest, nem valódi csillagszínkép. Vörös törpéknél ez változtat azon, mennyi
  fényt nyel el a levegő és a jég.
- A felhőket a modell minden lépésben a páratartalomból számolja újra; a felhővizet nem viszi
  a szél.
- A jégnek és a hónak egyetlen albedója van minden színre.
- A vízen kívül csak egy gáz tud kicsapódni, rögzített aránnyal.
- Nincsenek folyók és tavak: amit a talaj nem tart meg, az eltűnik a modellből.
- Nincs növényzet, kémia, por, aeroszol.
- Nincs elnyelési adat 100 K alatt és néhányszor tíz bar fölött.
- Domborzat: a lemezek pillanatképek (a kontinensek nem vándorolnak), nincs izosztázia, és
  hogy egy bolygón van-e lemeztektonika, azt te választod, a modell nem jósolja meg.
- A *What to expect* gyors becslése egyetlen légoszlop felhők, nappal–éjszaka és sarkok
  nélkül: a beállításhoz ad támpontot, nem eredmény.

## Ellenőrizték-e?

Ami megvan:

- **Több mint 200 automatikus teszt** méri a részeket ismert válaszokhoz: a tömeg, a víz és
  az energia megmaradása, az áramlási mag pontos megoldásai, az óceán egyezése azzal a
  programmal, amiből átírtuk, a pontosan folytatódó újraindítás.
- **Két teljes éghajlat közölt modellekhez mérve**, a TRAPPIST-1e THAI-esetei (1 bar N₂
  400 ppm CO₂-vel). *Ben 1, a száraz bolygó:* 150 keringés után, egyensúlyban az ExoGCM 214 K globális átlagos
  felszíni hőmérsékletet, 160 W/m² kisugárzást és 0,28-as bolygóalbedót ad (a légkör tetején
  2 W/m² megmagyarázatlan eltéréssel). A THAI-összehasonlítás négy modellje
  (Turbet és mtsai 2022, 4. táblázat) 213–220 K-t, 160–164 W/m²-t és 0,27–0,30-at ad.
  *Hab 1, az óceánbolygó:* 1500 keringés után (az előírt 300 K-es indulásból; az átlag a végén
  száz keringésenként 0,1 K-nél kevesebbet változott) az ExoGCM 241 K-t és 0,25-ös
  bolygóalbedót ad, a csillag alatt a gömb 14%-án nyílt vízzel; a négy modell 232–246 K-t és
  0,22–0,28-at (Sergeev és mtsai 2022, 4. táblázat).
- A Föld kontinensekkel a helyes mintázatokat adja (passzátszelek, futóáramlások, esőövek, hó
  és tengeri jég a jó helyen), de szürke sugárzással kb. 13 K-nel hidegebb a valódinál, és
  túl sok rajta a tengeri jég.
- A Mars visszaadja a CO₂-légkör évszakos lélegzését.

Ami **nincs** meg: ezeknél a globális átlagoknál több (térképek, nappali és éjszakai oldal,
felhők, légkörzés), a CO₂-légkörű THAI-esetek (Ben 2, Hab 2), a Föld sávos sugárzással a
megfigyelésekhez mérve, teljes éghajlatok az ExoPlaSimmel. Addig a modell számai becslések.

## Ha valami nem megy

**„Cannot listen on port 8050”** – már fut egy példány, vagy más program használja a portot.
Indítsd így: `exogcm --port 8060`.

**Az oldal azt írja: „server not reachable”** – a terminálban futó program leállt. Indítsd
újra; a futásaid a lemezen megvannak. A félbemaradt futás a *Continue from run* résszel az
utolsó mentett állapotából folytatható.

**Start után egy percig nem történik semmi** – az a fordítás (a monitor *compiling*-ot ír, és
számolja a másodperceket). Három perc fölött baj van: jelezd.

**Az induló sorok szerint „computing on: CPU”, pedig van NVIDIA kártyám** – Windowson a kártya
csak Dockeren (A út) vagy WSL2-n (C út) át érhető el. Dockerben futtasd a 3. lépés próbáját;
ha az hibát ad, frissítsd az NVIDIA-illesztőt és a Docker Desktopot, és nézd meg, hogy a
Docker Desktop a WSL 2 motort használja-e (Settings → General).

**A futás azonnal „out of memory” hibával leáll** – vedd lejjebb a felbontást, vagy zárd be a
videokártyát használó más programokat (játék, képgenerátor).

**A futás egy idő után NaN-nal leáll** – a modell „elszállt”: a szél vagy a hőmérséklet
kiment abból a tartományból, amit kezelni tud. Szélsőséges beállításoknál fordul elő (nagyon
ritka vagy nagyon sűrű levegő, nagyon erős fény). Próbálj több *steps per day*-t (Run →
Advanced), és írd meg a beállításokat.

**A Start gomb szürke** – a mellette lévő lista megmondja, miért: lehetetlen beállítás, vagy
hiányzó adatkészlet (a Data kártyán ott a gomb hozzá).

**Furcsán viselkedik a bolygóm** – először a *What to expect* panelt nézd meg: a legtöbb
meglepetés ott van leírva (nincs tenger, amiből párologna; kifagyó gáz; víz tengeri jég nélkül).

## Hol vannak a fájljaid

Az `exogcm` mappában, amit letöltöttél:

```
data/ktables, data/cia, data/mtckd     a letöltött elnyelési adatok
data/maps                              a Föld térképei, importált és generált térképek (*.npz)
data/presets                           a saját előbeállításaid (*.json, sima szöveg)
runs/<dátum-idő>_<név>/                futásonként egy mappa: config.json, progress.log, snapshots/
```

Másik gépre költöztetéshez a `data` és a `runs` mappát másold át.

## Hibajelentés

Nyiss egy bejelentést itt: <https://github.com/gaberun24/exogcm/issues> (magyarul is
lehet), és írd meg:

1. mit csináltál, és mire számítottál;
2. milyen gépen (operációs rendszer, videokártya vagy processzor), és melyik úton telepítetted;
3. csatold a futás **`config.json`** fájlját és a **`progress.log`** végét (mindkettő a futás
   mappájában és a Download gomb zip-fájljában van). Ebből a kettőből a futás pontosan
   megismételhető.

A fizikailag furcsának tűnő eredmény ugyanolyan hasznos jelzés, mint az összeomlás: írd meg,
mire számítottál és miért.

## Köszönet és licenc

Az ExoGCM az **ExoPlaSim** (Adiv Paradise és társai) és a **PlaSim** (Hamburgi Egyetem
Meteorológiai Intézete: Frank Lunkeit, Edilbert Kirk, Klaus Fraedrich és munkatársaik)
származékos műve; a hivatkozások és a letöltött adatok forrásai az angol
[README](README.md#credits-and-license) végén vannak.

Írta Hájas Gábor, a Claude (Anthropic) programozó-segéddel.

**Licenc: GPL-2.0**, a PlaSim / ExoPlaSim származékaként. Lásd: [LICENSE](LICENSE).
