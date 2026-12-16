# Dataset design: the GreenFields Co-op world bible

This file is the single source of truth used to write the synthetic corpus in `data/`.
It is **not** part of the corpus (the loader only reads `data/`). Everything here is
fictional. Any resemblance to real organisations, people, products or places is accidental.

Each eval question in `eval/questions.jsonl` was designed together with this bible: the
"Planted facts" section lists which document must contain which fact, so that the
reference answers and source document IDs are correct by construction. After the corpus
was written, every planted fact was checked with `tests/test_dataset.py`.

---

## 1. The organisation

- **Name:** GreenFields Co-op (also "GreenFields", "the co-op").
- **Region:** the Larkspur Valley. Main town: **Ashford Crossing**.
- **Headquarters:** **Millbrook Depot**, 12 Granary Lane, Ashford Crossing. The depot has the office,
  the workshop, the equipment yard, the wash bay, the locked chemical store, the demonstration
  greenhouse and the **Kestrel Cold Store**.
- **Founded:** 1987 by 23 founding families. (This fact appears ONLY in the grower handbook.)
- **Members (2026):** 142 member farms: 118 Full Members, 19 Associate Members, 5 Youth Growers.
  About 9,800 ha farmed in total.
- **Office hours:** Mon–Fri 07:30–16:30; also Sat 08:00–12:00 during harvest (August–October).
- **Main phone:** (555) 0147-200. After-hours equipment emergency line: (555) 0147-299.
- **Online system:** the **GreenFields Field Portal** (members book equipment, see soil test
  results, log spray records, see TS-8 probe data).
- **Timeline:** 1987 founded · 1994 Heron Lake irrigation agreement · 2003 Kestrel Cold Store built ·
  2012 seed bank founded · 2019 Margaret Okafor becomes General Manager · 2024 Field Portal launched ·
  2026 SkyScout D2 drone bought.

## 2. People

Staff (phone extensions appear ONLY in the staff directory):

| Name | Role | Ext. |
|---|---|---|
| Margaret "Maggie" Okafor | General Manager | 201 |
| Hannah Liu | Membership & Finance Officer | 205 |
| Tomás Reyes | Agronomy Lead | 210 |
| Dr. Elena Varga | Plant Health Specialist | 212 |
| Samuel Whitfield | Equipment & Workshop Manager | 214 |
| Billy Tran | Workshop Technician | 215 |
| Priya Nair | Irrigation & Water Coordinator | 220 |
| Odette Marchand | Seed Bank Curator | 225 |
| Grace Holloway | Cold Store Supervisor (Kestrel Cold Store) | 230 |

Board of directors (2026):

| Name | Board role | Farm | Zone | What they grow |
|---|---|---|---|---|
| Joseph Mbeki | Chair | Cedar Hollow Farm (310 ha) | A | mixed arable: winter wheat, canola, barley |
| Dev Patel | Vice Chair until the May 2026 AGM, then director | Stonebridge Farm | A | soybeans, sweet corn |
| Anika Johansson | Director, elected Vice Chair at the May 2026 AGM | North Meadow Dairy | B | dairy, forage, cover crops |
| Ruth Calloway | Director | Willow Bend Orchard | D | apples |
| Carlos Ortega | Director and Board Secretary (writes the minutes) | Ortega Family Farm | C | strawberries, greenhouse tomatoes |

Other members: Lars Eriksen (Eriksen Potato Co., potatoes, Zone B) · Fiona Gallagher (Bramble Hill
Farm, strawberries, Zone C) · Kwame Asante (Sunfield Acres, sweet corn and winter wheat, Zone A) ·
Mei Tanaka (Little Fern Market Garden, 3.2 ha, Zone C, Youth Grower member since 2025).

**Plot 7** is the co-op's long-term demonstration plot. It is on **Cedar Hollow Farm**.

## 3. Places and irrigation zones

- **Heron Lake Reservoir:** main water source, 48,000 ML capacity. Level on 1 March 2026: **62%**.
  Level in mid-September 2026: 41%.
- **North Canal** (gates N1–N4) and **South Canal** (gates S1–S3). The **Terrace Pump Station**
  (pumps TP-1 and TP-2) lifts water from Heron Lake to the Upper Terraces.

| Zone | Name | Soil | Area | Irrigation | Water source |
|---|---|---|---|---|---|
| A | East Flats | loam | ~4,100 ha | RainLine CP-3 centre pivots CP-A1 … CP-A6 | North Canal gates N1 and N2 |
| B | Riverside | silty alluvial, flood-prone | ~2,300 ha | furrow irrigation and travelling guns | South Canal gates S2 and S3 |
| C | Upper Terraces | sandy, free-draining | ~1,600 ha | drip and micro-sprinklers | Terrace Pump Station |
| D | Orchard Belt | deep loam on slopes | ~1,800 ha | DripWise DW-50 drip | North Canal gates N3 and N4 |

Gate S1 serves the Ashford Crossing town parks (not a co-op zone).

## 4. Crops and varieties

| Crop | Variety | Key facts |
|---|---|---|
| Winter wheat | **GF Amberline** | sow 25 Sept–20 Oct; drill **2.5–4 cm deep**; 150 kg/ha seed (target 300 plants/m²); Precisa SD-12 drill; N split 40 kg/ha at tillering (March) + 80 kg/ha at stem extension (April); diseases PD-207, PD-214; harvest late July–mid August with the CX-9; deliver at ≤ 14.5% moisture; 2026 average yield 7.8 t/ha |
| Potatoes | **Ridgeback Russet** (main processing variety) and **Larkspur Gold** | Ridgeback Russet blight resistance rating **3 out of 9 (susceptible)**; Larkspur Gold rating 7 out of 9, recommended for Zone B; plant in April; harvest Sept–Oct with Tuberlift TL-2; pests PD-311, PD-520; diseases PD-101, PD-102 |
| Sweet corn | **Golden Larkspur** | sow mid-May when soil ≥ 12 °C; rows 75 cm, 20 cm in row; pest PD-305 |
| Greenhouse tomatoes | **Crimson Vale** | day 21–24 °C, night 16–18 °C; DW-50 drip; PD-101 and PD-102 can occur |
| Apples | **Larkspur Pippin** (main) and **Redwing** | Zone D; PD-402, PD-418; harvest September; stored in Kestrel CA rooms |
| Soybeans | **GF Haven S-12** | sow May; PD-610 |
| Strawberries | **Valley Jewel** | Zone C; harvest June–July; PD-503; pick every 2 days, chill within 2 hours |
| Malting barley | **Brightwater** (current), **Copperfield** (new, under trial) | spring-sown in March; PD-214; malting spec protein 9.5–11.5%, germination ≥ 98% |
| Canola | **Larkspur Yellow** hybrid | PD-610, PD-520 |
| Cover crops | rye–vetch mix, phacelia | after potatoes and before spring crops |

Rotation rule (handbook): potatoes no more than 1 year in 4 on the same field.

## 5. Pest and disease codes

The co-op gives every pest and disease a code: PD-1xx potato/tomato diseases, PD-2xx cereal
diseases, PD-3xx field-crop insects, PD-4xx orchard, PD-5xx soft fruit and virus vectors,
PD-6xx oilseed/legume diseases.

| Code | Name | Crops | Key facts |
|---|---|---|---|
| PD-101 | Late blight (*Phytophthora infestans*) | potatoes, tomatoes | dark, water-soaked, greasy-looking leaf lesions, white fuzzy growth under leaves in humid weather; spreads fast after rain; "Smith Period" = two consecutive days with min temp ≥ 10 °C and ≥ 11 hours of relative humidity ≥ 90%; must be reported to the Plant Health Specialist within 24 hours; destroy infected plants; protectant mancozeb at 7-day intervals, switch to a cymoxanil-based curative product after a Smith Period; apply with the co-op's AquaMist SP-200 sprayer fitted with TF-03 twin-fan nozzles at 250 L/ha |
| PD-102 | Early blight (*Alternaria solani*) | potatoes, tomatoes | brown spots with concentric "target" rings, older leaves first |
| PD-207 | Stripe rust / yellow rust (*Puccinia striiformis*) | wheat | yellow stripes of pustules along leaves; spray triazole when first seen on the top three leaves |
| PD-214 | Fusarium head blight / head scab (*Fusarium graminearum*) | wheat, barley | bleached spikelets, pink-orange spore masses; produces the mycotoxin DON; risk when warm (≥ 15 °C) and wet at flowering; triazole at early flowering (GS61–65); grain above 1.25 ppm DON is rejected by the malting buyer |
| PD-305 | Corn earworm (*Helicoverpa zea*) | sweet corn | pheromone traps; spray threshold 10 moths per trap per week |
| PD-311 | Colorado potato beetle | potatoes | yellow-orange adults with 10 black stripes; spray when 1.5 larvae per plant or 25% of plants defoliated |
| PD-402 | Apple scab (*Venturia inaequalis*) | apples | olive-green to black velvety spots; protectant spray from green tip |
| PD-418 | Codling moth (*Cydia pomonella*) | apples | pheromone traps; first spray 250 degree-days after biofix; mating-disruption dispensers |
| PD-503 | Spotted wing drosophila (*Drosophila suzukii*) | strawberries | vinegar traps; harvest every 2 days; chill fruit fast |
| PD-520 | Green peach aphid (*Myzus persicae*) | potatoes, canola | virus vector |
| PD-610 | Sclerotinia stem rot | canola, soybeans | white mould, hard black sclerotia |

## 6. Equipment (co-op owned, kept at Millbrook Depot)

| Asset ID | Machine | Key facts |
|---|---|---|
| EQ-T01, EQ-T02 | **Harrowfield HT-450** tractor, 180 hp | service every 250 engine hours; fault codes: **F-07** low fuel pressure; **F-12 hydraulic oil temperature high** (do not switch off at once: stop work, let the engine idle for 5 minutes, check the oil-cooler fins for chaff and clean them, check hydraulic oil level, ISO VG 46 oil); **F-21** PTO clutch slip; operators need the "Tractor Safety Level 2" certificate |
| EQ-S03 | **AquaMist SP-200** trailed boom sprayer | **2,000 L tank, 24 m boom; standard rate 200 L/ha, so one tank covers about 10 ha**; nozzles TF-03 twin-fan (fungicides, used at 250 L/ha for the blight programme) and AI-02 air-induction (herbicides, low drift); calibrate every 2 weeks in season, ±5% tolerance; never spray when wind > 15 km/h; error codes **E-46** flow-meter signal lost, **E-47 boom pressure sensor fault** (check the sensor connector in the left boom-section junction box and clean the inline pressure filter; if it persists, stop spraying and call the workshop), **E-51** tank agitator stalled |
| EQ-D04 | **Precisa SD-12** seed drill, 6 m, 48 coulters | calibration "rotation test" before each crop |
| EQ-C05 | **Granmaster CX-9** combine harvester (green livery), 9 m header | always run by a co-op operator; warnings: **W-03** grain tank full, **W-09 sieve overload** (shown with a beeping alarm; reduce ground speed by 1–2 km/h, open the upper sieve by 2 mm, check for wet or green straw), **W-14** rotor speed low; major service every 500 hours |
| EQ-P06 | **Tuberlift TL-2** two-row potato harvester | **biosecurity wash-down**: (1) scrape off soil at the field edge, (2) pressure-wash at the Millbrook Depot wash bay, (3) disinfect with 2% Virkon S solution, 10-minute contact time, (4) the workshop technician on duty signs the wash-down log |
| CP-A1 … CP-A6 | **RainLine CP-3** centre pivots (Zone A) | **ALARM 1** low water pressure; **ALARM 3 tower misalignment safety stop** (do not restart; walk the pivot and look for a tower stuck in a wheel rut; report it to the Equipment & Workshop Manager); **ALARM 5** end-gun fault |
| – | **DripWise DW-50** drip system (Zone D orchards, greenhouses) | emitters 2.3 L/h |
| – | **TerraSense TS-8** soil moisture probes | measure volumetric water content (VWC) at 10/20/40/60 cm; battery lasts 2 years; data on the Field Portal |
| – | **SkyScout D2** drone | multispectral camera, NDVI maps, max height 120 m, licensed pilot only; bought in 2026 (budget $18,500 approved in January 2026) |

## 7. Rules and policies

**Membership** (policy-membership):
- Full Member: farm ≥ 5 ha; one-time share purchase **$1,500**; annual fee **$240** (from 1 July 2026,
  previously $220); one member, one vote; can stand for the board.
- Associate Member: farm < 5 ha, or processors/partners; annual fee **$90**; no vote; cannot stand for
  the board; pays member prices for services and equipment.
- **Youth Grower:** under 30 when applying, any farm size; **annual fee waived for the first two years**;
  if the farm is ≥ 5 ha they may pay the $1,500 share in three yearly instalments.
- Joining: form **M-1**, two referees who are Full Members, approval at the next monthly board meeting,
  induction with the Membership & Finance Officer.
- Invoices due in 30 days; then 1.5% interest per month. Leaving: 12 months' written notice; share
  repaid at par ($1,500).
- Patronage dividend: declared at the AGM, based on purchases.

**Equipment booking** (policy-equipment-booking):
- Book on the Field Portal or with the workshop.
- **Full Members may book up to 21 days ahead; Associate Members and Youth Growers up to 10 days ahead.**
- Associate Members and Youth Growers pay member rates.
- Harvest season (Aug–Oct): max 3 consecutive days per booking.
- Cancelling < 48 hours before: 25% of the booking estimate is charged.
- Collect from Millbrook Depot from 07:00; return by 18:00, clean.
- CX-9 always comes with a co-op operator; HT-450 needs "Tractor Safety Level 2".
- Anything used in Zone B potato fields goes through the biosecurity wash-down.
- Damage must be reported within 24 hours; the member pays for repairs caused by misuse.

**Water allocation** (irrigation-water-allocation-policy):
- Season 1 April – 31 October. Baseline allocation **4.2 ML per irrigated hectare per season**.
- If Heron Lake Reservoir is below **70% on 1 March**, the board may reduce allocations by resolution
  (recorded in the board minutes).
- Water trading between members via the Irrigation & Water Coordinator, max 20% of a member's allocation,
  $25 admin fee per trade. Over-use penalty **$85 per ML** over allocation. Meters read monthly.

**Chemical safety** (policy-chemical-safety):
- Locked chemical store at Millbrook Depot; full PPE (nitrile gloves, coverall, face shield when mixing,
  respirator for some products); record every spray on the Field Portal within 24 hours;
  triple-rinse empty containers; no spraying when wind > 15 km/h or rain is forecast within 2 hours;
  **re-entry interval after mancozeb: 24 hours**; after cymoxanil products: 12 hours;
  after triazoles: 12 hours; always obey the product label if it is stricter.

**Kestrel Cold Store** (policy-cold-storage; supervisor Grace Holloway):
- Rooms 1–2: controlled atmosphere (CA) for apples, **0.5–1.5 °C (target 1 °C), 90–95% relative humidity**.
- Room 3: potatoes — processing potatoes (Ridgeback Russet) 7 °C, 95% RH; table potatoes 4 °C.
- Room 4: soft fruit, 0–1 °C, strawberries chilled within 2 hours of picking.
- Room 5: general produce. Room 6: seed bank (5 °C, low humidity; curator Odette Marchand).
- Intake 06:00–20:00 in harvest season. Pallet space $4.20 per pallet per week for members.
- A feasibility study for two more rooms (Rooms 7–8) was approved in September 2026.
  **No cost figure for the expansion appears anywhere.**

## 8. Meetings (board minutes are written by Carlos Ortega, Board Secretary)

1. **14 January 2026 – board (annual planning):** 2026 budget approved; SkyScout D2 drone purchase
   approved (budget $18,500) to start a drone scouting service; decision on a second sprayer deferred to
   September; water outlook to be reviewed in March.
2. **11 March 2026 – board:** Priya Nair reports Heron Lake at 62% on 1 March, below the 70% trigger.
   **Resolution: reduce all 2026 irrigation allocations by 15%** (vote 5–0). Priya Nair to issue
   Revision 2 of all zone schedules by 1 April; night irrigation encouraged. Dr. Varga presents the 2026
   IPM plan. (The minutes give the percentage only, NOT the resulting ML/ha figure.)
3. **20 May 2026 – Annual General Meeting** at Ashford Crossing Community Hall, 97 members present
   (quorum 30): Full Member annual fee raised from $220 to $240 from 1 July 2026 (81 for, 12 against,
   4 abstentions); patronage dividend of 3.2% on 2025 purchases; Anika Johansson elected Vice Chair
   (Dev Patel stepped down as Vice Chair but stays a director); 2025 accounts approved (turnover
   $14.6 million, presented by Hannah Liu); Youth Grower mentorship scheme approved.
4. **8 July 2026 – emergency meeting:** late blight (PD-101) confirmed by Dr. Elena Varga on 6 July at
   Eriksen Potato Co. in Zone B, on **Ridgeback Russet** fields, after Smith Period conditions on
   3–4 July. Actions: all potato growers in Zones A and B apply a protectant spray within 72 hours,
   then every 7 days; the co-op SP-200 sprayer is reserved for potato growers for two weeks; infected
   patches destroyed; **the Tuberlift TL-2 harvester must go through the biosecurity wash-down described
   in its manual before leaving Zone B**; daily SMS blight-risk alerts; Larkspur Gold recommended for
   Zone B in 2027.
5. **16 September 2026 – board (harvest review):** wheat average 7.8 t/ha; blight losses about 6% in
   Zone B; **trial of Copperfield malting barley at Plot 7 at Cedar Hollow Farm** for the 2027 season,
   managed by Tomás Reyes; Granmaster CX-9 500-hour major service in October by Samuel Whitfield;
   Kestrel Cold Store expansion feasibility study approved (report due January 2027); second AquaMist
   SP-200 approved for 2027; reservoir at 41%.

## 9. Pricing (data/pricing-2026.csv)

Columns: `item_code,category,item,unit,member_price_usd,non_member_price_usd,notes`. Selected rows
(the CSV has about 35 rows):

| item_code | item | unit | member | non-member | notes |
|---|---|---|---|---|---|
| MEM-FULL-SHARE | Full Member share (one-time) | per member | 1500.00 | | repaid at par after 12 months' notice |
| MEM-FULL-ANNUAL | Full Member annual fee | per year | 240.00 | | from 1 July 2026 (previously 220.00) |
| MEM-ASSOC-ANNUAL | Associate Member annual fee | per year | 90.00 | | |
| MEM-YOUTH-ANNUAL | Youth Grower annual fee | per year | 0.00 | | waived for first two years, then the fee of the member's tier |
| RENT-HT450-HR | Harrowfield HT-450 tractor | per engine hour | 38.00 | 52.00 | operator not included |
| RENT-SP200-HA | AquaMist SP-200 sprayer | per hectare | 11.00 | 15.00 | tractor not included |
| RENT-SD12-HA | Precisa SD-12 seed drill | per hectare | 14.00 | 19.00 | |
| RENT-CX9-HA | Granmaster CX-9 combine with operator | per hectare | 48.00 | 62.00 | operator included |
| RENT-TL2-HA | Tuberlift TL-2 potato harvester | per hectare | 95.00 | 120.00 | includes biosecurity wash-down |
| SV-DRN-01 | SkyScout D2 drone scouting with NDVI map | per hectare | 6.50 | 9.00 | minimum charge 20 ha |
| SV-SOIL-BAS | Soil test ST-Basic | per sample | 28.00 | 36.00 | |
| SV-SOIL-FUL | Soil test ST-Full | per sample | 64.00 | 80.00 | |
| CS-PAL-WK | Kestrel Cold Store pallet space | per pallet per week | 4.20 | 6.00 | |
| WATER-OVER | Water used over allocation | per ML | 85.00 | | penalty |

## 10. Forbidden topics (needed for the "not in the data" questions)

No document may mention: **insurance** of any kind; **quinoa**; **hiring seasonal or overseas
workers, visas or labour recruitment**. No document may give a cost for the Kestrel Cold Store expansion.

## 11. Planted facts → eval questions

| Q | Type | Fact | Must appear in |
|---|---|---|---|
| q01 | lookup | Full Member annual fee is $240 (from 1 July 2026) plus a one-time $1,500 share | policy-membership, pricing-2026, minutes-2026-05-20-agm |
| q02 | lookup | Kestrel apple CA rooms: 0.5–1.5 °C, target 1 °C, 90–95% RH | policy-cold-storage (only) |
| q03 | lookup | Irrigation & Water Coordinator is Priya Nair, ext. 220 | directory-staff-and-contacts (only doc with extensions) |
| q04 | lookup | GF Amberline drilled 2.5–4 cm deep | crop-winter-wheat |
| q05 | lookup | Re-entry interval after mancozeb is 24 hours | policy-chemical-safety (only) |
| q06 | lookup | SP-200: 2,000 L tank, 200 L/ha standard rate → about 10 ha per tank | equipment-aquamist-sp200-sprayer |
| q07 | lookup | Founded in 1987 by 23 founding families | handbook-grower-2026 (only) |
| q08 | keyword | E-47 = boom pressure sensor fault + fix steps | equipment-aquamist-sp200-sprayer (only) |
| q09 | keyword | PD-214 = Fusarium head blight | pest-pd214-fusarium-head-blight, pest-ipm-overview |
| q10 | keyword | SV-DRN-01 costs members $6.50/ha, minimum 20 ha | pricing-2026 (only) |
| q11 | keyword | HT-450 F-12 = hydraulic oil temperature high + steps | equipment-harrowfield-ht450-tractor (only) |
| q12 | keyword | Gate S2 serves Zone B, open Tue & Fri 05:00–11:00 | irrigation-schedule-zone-b (only) |
| q13 | multi-hop | Zone A uses RainLine CP-3 pivots → ALARM 3 = misalignment stop, report to the Equipment & Workshop Manager → that is Samuel Whitfield (ext. 214) | irrigation-schedule-zone-a, equipment-rainline-cp3-pivot, directory-staff-and-contacts |
| q14 | multi-hop | Late-blight note recommends the co-op SP-200 → $11/ha → 20 ha = $220 | pest-pd101-late-blight, pricing-2026 |
| q15 | multi-hop | Copperfield barley trial at Plot 7, Cedar Hollow Farm → Cedar Hollow Farm is Joseph Mbeki's | minutes-2026-09-16-board, directory-staff-and-contacts (the ONLY docs that may link Cedar Hollow Farm to its owner are the directory; the September minutes must not say who owns Cedar Hollow Farm) |
| q16 | multi-hop | Outbreak variety Ridgeback Russet → resistance rating 3/9 | minutes-2026-07-08-emergency (variety, no rating), crop-potatoes (rating) |
| q17 | multi-hop | Baseline 4.2 ML/ha cut by 15% → 3.57 ML/ha | irrigation-water-allocation-policy (baseline), minutes-2026-03-11-board (15%) — no document states 3.57 |
| q18 | multi-hop | TL-2 wash-down required after outbreak → the four steps | minutes-2026-07-08-emergency, equipment-tuberlift-tl2-harvester |
| q19 | multi-hop | Associate books 10 days ahead → CX-9 $48/ha member rate incl. operator | policy-equipment-booking, pricing-2026 |
| q20 | vague | "greasy patches on potato leaves after rain" → late blight PD-101 actions | pest-pd101-late-blight |
| q21 | vague | "big green machine beeping about the sieve" → CX-9 W-09 sieve overload | equipment-granmaster-cx9-combine |
| q22 | vague | "when do I water the apple trees" → Zone D DW-50 schedule | irrigation-schedule-zone-d-orchard |
| q23 | vague | "discount for young farmers" → Youth Grower fee waiver | policy-membership, pricing-2026 |
| q24 | summary | AGM decisions | minutes-2026-05-20-agm |
| q25 | summary | how pests and diseases are managed (IPM) | pest-ipm-overview |
| q26 | summary | pesticide safety rules | policy-chemical-safety |
| q27 | summary | the 2026 water situation | minutes-2026-03-11-board, irrigation-water-allocation-policy, irrigation-schedule-zone-a, minutes-2026-09-16-board |
| q28 | not in data | seasonal / overseas worker hiring | — |
| q29 | not in data | crop insurance | — |
| q30 | not in data | quinoa yields | — |
