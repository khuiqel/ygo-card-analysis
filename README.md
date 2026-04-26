# Predicting the "Type" of a Yu-Gi-Oh! card

Have you ever wondered what traits are common to Yu-Gi-Oh! cards? Because I sure have. This is a simple analysis of banned cards and the "Type" of a card. Uses machine learning to make predictions.

## Notebooks

1. [Basic data preparation](dataframe-1.ipynb)
1. [Data cleaning and separating into two separate dataframes](dataframe-2.ipynb)
1. [Graphs!](graphs.ipynb)
1. [Banned card analysis](banned.ipynb)
1. [Predicting Monster card type](monster-type.ipynb)

## Requirements (if you want to run the notebooks yourself)

* Python
* Jupyter: `pip install jupyterlab` or `pip install notebook`
* scikit-learn, pandas, numpy, joblib, matplotlib: `pip install scikit-learn pandas numpy joblib matplotlib`

## Introduction

Yu-Gi-Oh! cards are well-known for all having unique effects. The classic Pot of Greed ([what does it do?!](https://youtu.be/wuH84iNLJ8U)) is banned because it's a net positive in every deck. [Mystic Mine](https://yugipedia.com/wiki/Mystic_Mine) is banned because it completely stalls the game. Jinzo isn't banned, despite negating *all* Trap cards, because there are plenty of counters.

However, predicting the ban status of a card given its other attributes is not easy. One-hot encoding most card effects simply isn't useful enough for an ML model to make good guesses. In addition, the dataset is very unbalanced, with ~1.6% of all cards having some restriction (~2.3% when not counting for "Upcoming" cards, see [Methodology](#methodology) for what that means).

Therefore, something more interesting needs to be predicted. There are 6 "Monster card types" which make the game cooler: Fusion & Ritual (original & GX), Synchro (5D's), Xyz (ZEXAL), Pendulum (ARC-V), Link (VRAINS). Given the Monster's attributes, what kind of accuracy can be achieved by trying to predict the Monster card type?

As "Monster card type" can easily be confused with "Monster type", which includes stuff like "Machine", "Spellcaster", "Fairy", "Dragon", and "Insect" to name a few, "Monster card type" will be referred to as "special type" from here on.

## TL;DR

For predicting banned cards, there simply isn't enough data to draw good conclusions from. The ML models generally memorized that most cards aren't banned.

For predicting the special type of the Monster cards, the models achieved ~85% accuracy. Evaluating the quality is a bit difficult since Pendulum Monsters have a second special type.

## Basic Yu-Gi-Oh! rules

This is the extremely short list of rules you need to know to understand this project. (And if you have seen the anime, don't worry, they don't play by the rules.)

* You have 40 cards in your Deck. You may not change your Deck once you start a game.
* Each of the Monster special types have their own Summoning conditions. Generally, the later they were introduced, the easier they are to Summon.
* This is the *classic* board (before Pendulum and Link Monsters were introduced). Note the 5 Monster Zones and 5 Spell/Trap Zones. Destroyed cards go to the Graveyard.

![board](assets/Mat-DemoDay-YuGiOh5Ds.png)

And here are examples of the 8 Monster card types, which are "Normal" and "Effect" plus the 6 special types. Note that Pendulum Monsters have a second type, which totally isn't going to complicate things (*foreshadowing*).

![monster special types](assets/Monster-Types.jpg)

Pendulum Monsters have a second type, so here's an example of what that looks like. Pendulum+Pendulum doesn't exist, and no Pendulum+Link Monsters have been released.

![monster pendulum](assets/Monster-Pendulum.jpg)

## Data Sources

[Someone else](https://github.com/Pietracoops/yugioh_cardlist_scraper/releases) scraped [Yugipedia](https://yugipedia.com/wiki/Yugipedia) and other sources for all the cards, so I will use that. The cards are separated by the pack they are in, so there will be plenty of duplicates. I don't think "Passcode" is unique so duplicates will be removed on "Name". This data source does not have anime-only cards, which is good because the anime doesn't even play by the rules.

I will *not* use tournament results to predict the ban status. This would probably have the highest accuracy, but that is looking at how the cards are used rather than the cards by themselves.

The data is very clean. Of the ~13000 cards, only a few were dropped for having missing data and <20 had their values manually fixed. The worst part is the cards that put their `summoning_condition` in `card_text`, but that only affected calculating `SummonsRequired`.

But the data isn't perfect. `effect_types` will be used to get the basic Effect types, but I have no idea what `card_actions` is; why is that different from Effect? More importantly, "actions" and "Effect types" are user-set, meaning they can change over time while the actual card text doesn't change. Like half of the cards I randomly looked up did not match in that aspect.

## Methodology

### Data preprocessing

* There are "illegal" cards, which are different from banned in that "illegal" cards have some text like "cannot be used in a duel" printed on the card. Since they can't be used in a Duel, they may as well not exist.
* The [Egyptian God](https://yugipedia.com/wiki/Egyptian_God) cards will not be considered. The ones in the anime can do basically anything, and the tournament-legal ones have an exclusive "DIVINE" Attribute, so no matter what they will not be useful in predicting other cards.
	* If you have never seen the anime, here are the Egyptian God cards: [Obelisk the Tormentor](https://yugipedia.com/wiki/Obelisk_the_Tormentor_(anime)), [Slifer the Executive Producer](https://yugipedia.com/wiki/Slifer_the_Sky_Dragon_(anime)), and [Mega Ultra Chicken](https://yugipedia.com/wiki/The_Winged_Dragon_of_Ra_(anime)). Of course those are their real names, I would never lie.
* [Exodia](https://yugipedia.com/wiki/Exodia_the_Forbidden_One) is allowed. It has a very unique and iconic effect, but it's not game-destroying like the Egyptian God cards.
* Monsters with '?' ATK/DEF are allowed, as that usually means their ATK/DEF is set by the card's effect. Should the Effect be negated, it would have 0, so those can be safely filled with 0.
* Link Monsters don't have a DEF, so they will be given a DEF of 0 just to fit in with the rest of the cards. They also don't have a Level, so their "Rating" will be used instead. Though the max Rating is 6 while the max Level is 12, so their Rating will be multiplied by 2 in an attempt to fit in easier.

### Banned cards

The goal is to predict the `Status` of the card given its other attributes. Apparently "OCG" is the ruleset used in Asia and "TCG" is the ruleset played everywhere else, so I will use "TCG". A card that is "Forbidden" means 0 can be in the Deck (so it's banned), "Limited" means 1, "Semi-Limited" means 2, and "Unlimited" means 3.

* There are some cards that have been released in OCG but not TCG. Their "UpcomingTCG" status will be used.

### Type of the Monster cards

The goal is to predict the Monster's special type. Here's the full list:

* Normal
* Effect
* Fusion
* Ritual
* Synchro
* Xyz
* Pendulum (remember that all Pendulum Monsters have a second special type)
* Link

There are other semi-special types, such as "Union" and "Tuner", but those are not interesting enough to be predicted. More importantly, they don't have special summoning conditions like the main 6.

There is one important caveat on Monster card types: "Effect" means it has an Effect (the reason why Yu-Gi-Oh! cards can really do anything), and "Normal" means it doesn't have an Effect. Therefore, a Monster can have one of the 6 special types plus either "Normal" or "Effect". For the purposes of this project, a new type called "Regular" will be used instead, and it means the card is not one of the special types, except Pendulum can also be "Regular". (Also Pendulum Monsters can have a "Pendulum Effect" without being an "Effect" Monster. That won't be considered a special case.)

With that in mind, here is the list that will be predicted:

* "Regular"
* Fusion
* Ritual
* Synchro
* Xyz
* Pendulum
* Link

Spells/Traps will not be used for this section, as they are not Monsters. (Some [Spells/Traps *become* a Monster](https://yugipedia.com/wiki/Trap_Monster), but those are very different. I'm not making my data processing even more complex just for a few cards.) About 2/3 of all cards are Monsters.

## Graphs

Everyone loves graphs!

![atk vs. def](images/atkdef-scatter.png)

![atk vs. lvl](images/attack-vs-level.png)

![level](images/level-hist.png)

![level link](images/level-hist-link.png)

![attack4](images/attack-hist-4.png)

![attack10](images/attack-hist-10.png)

![attack](images/attack-hist-all.png)

![attack link](images/attack-hist-all-link.png)

![defense](images/defense-hist.png)

![types general 1](images/type-graph-1.png)

![types general 2](images/type-graph-2.png)

![types pendulum 1](images/type-pendulum-graph-1.png)

![types pendulum 2](images/type-pendulum-graph-2.png)

## Results: Banned cards

I wasn't sure what error metric to use between MSE & MAE & RMSE, so I calculated them all. MSE is usually the standard, but as `CardLimit` is not outside the range 0-3, the typical error difference will be <1. Therefore, MSE would make the error smaller, so I think MAE should be the metric analyzed.

### Monsters

As Attributes are not used very much in the game, and my own biases thinking Attribute shouldn't have an effect on the ban status, I did a second run with the Attributes removed ("reduced features"). Using GridSearchCV to find the best hyperparameters, these are the results.

| Model                 | MSE | **MAE** | RMSE | reduced features MSE | **reduced features MAE** | reduced features RMSE |
| --------------------- | ------- | ----------- | ------- | ------- | ----------- | ------- |
| DummyRegressor        | 0.13297 | **0.07924** | 0.36465 | 0.13297 | **0.07924** | 0.36465 |
| LinearRegression      | 0.13137 | **0.08406** | 0.36244 | 0.13135 | **0.08366** | 0.36242 |
| SVR                   | 0.13519 | **0.14532** | 0.36769 | 0.13518 | **0.14521** | 0.36767 |
| KNeighborsRegressor   | 0.13244 | **0.07788** | 0.36393 | 0.13240 | **0.07870** | 0.36386 |
| DecisionTreeRegressor | 0.13080 | **0.07822** | 0.36167 | 0.13196 | **0.07907** | 0.36326 |

Using LinearRegression's coefficients (without Attributes), here are some insights found (remember that negative coefficient means smaller `CardLimit` meaning restricted/banned):

* Link Monsters are the most likely to be banned. This is surprising since Link Monsters are the newest Monster type, meaning game balance is already understood.
* "Regular" Monsters are the most likely "special type" to not be banned, and have nearly the same magnitude as Xyz.
* Xyz is the next most likely special type to be banned. This is surprising since they are balanced by activating their Effects requiring their limited "attachments," which generally only get added when they're summoned.
* Ritual Types have a positive coefficient, which shouldn't be surprising when 0 have a restriction.
* High ATK is less likely to get restricted. Maybe this is because Monsters with weird effects often have lower ATK, and it's usually easier to raise ATK than DEF. High `UnifiedLevel` does increase ban chance, but high `SummonsRequired` decreases the ban chance.
* Cards that support an archetype (`Supports_Archetype`) are less likely to be banned. This can be interpreted as unique cards get a restriction rather than cards in a set that synergize with each other.
* `Action_Activates if destroyed by battle` has a positive coefficient. This action is used in [some "One Turn Kill" combos](https://yugipedia.com/wiki/Dark_Magician_of_Chaos_OTK).
* `Action_Activates if destroyed by card effect` has the smallest coefficient (after `Type_Tuner`). This might be due to such actions being uncommon.

Here is SequentialFeatureSelector's results (though with only 30% of the data to speed up computation).

![sfs monster mse](images/SequentialFeatureSelector-monster-mse.png)

![sfs monster mae](images/SequentialFeatureSelector-monster-mae.png)

I was surprised at the restrictions by special type, so here's a graph to compare against the coefficients.

![restricted types 1](images/restricted-special-types-1.png)

![restricted types 2](images/restricted-special-types-2.png)

Check the notebook for some other analyses. In short, using 3 of the top features or all 4 numeric features (ATK/DEF/Level/`SummonsRequired`) gave similar errors.

### Spells/Traps

Using GridSearchCV to find the best hyperparameters, these are the results.

| Model                 | MSE | **MAE** | RMSE |
| --------------------- | ------- | ----------- | ------- |
| DummyRegressor        | 0.10667 | **0.08569** | 0.32661 |
| LinearRegression      | 0.10250 | **0.09080** | 0.32016 |
| SVR                   | 0.10756 | **0.11752** | 0.32796 |
| KNeighborsRegressor   | 0.10518 | **0.08569** | 0.32431 |
| DecisionTreeRegressor | 0.10224 | **0.08136** | 0.31975 |

Using LinearRegression's coefficients, here are some insights found (remember that negative coefficient means smaller `CardLimit` meaning restricted/banned):

* Spells are more likely to be banned than Traps. In some ways this is surprising because Traps have more varied Effects, but in other ways not surprising because Spells are faster than Traps.
* Quick-Play cards are less likely to be banned. One interpretation for this is Quick-Play Spells are intentionally made weaker to balance their speed, thus less likely to get a restriction.
* Continuous cards are more likely to be banned, which is unsurprising.
* `Effect_Lingering` has the largest coefficient by a long shot, and is negative. Maybe this is because such Effects will last the longest (excluding Continuous) and don't immediately activate.
* `Action_You draw cards` has a negative coefficient, meaning Pot of Greed has a chance to be correctly predicted.

Here is SequentialFeatureSelector's results (though with only 30% of the data to speed up computation).

![sfs spelltrap mse](images/SequentialFeatureSelector-spelltrap-mse.png)

![sfs spelltrap mae](images/SequentialFeatureSelector-spelltrap-mae.png)

### Unbalanced dataset difficulties

Since the dataset is so unbalanced, these models are generally memorizing that most cards do not have a restriction. Remember that at most 3 of the same card can be in the Deck, so the MAE will never be more than 3. The lowest predictions were ~2.7. Using just a portion of the features gave similar errors to using all features.

## Results: Monster card "special type"

This is a classification problem rather than a regression problem. Using GridSearchCV to find the best hyperparameters, these are the results.

| Model                  | Probability MSE (averaged) | **Probability MAE (averaged)** | Probability RMSE (averaged) | Binary MSE/MAE (averaged) | Top prediction is correct | 1st or 2nd prediction is correct |
| ---------------------- | ------- | ----------- | ------- | ------- | ------ | ------ |
| DummyClassifier        | 0.07825 | **0.07825** | 0.25757 | 0.07825 | 74.80% | 75.08% |
| LogisticRegression     | 0.03663 | **0.07080** | 0.18511 | 0.04691 | 84.72% | 85.05% |
| SVC                    | 0.03657 | **0.07308** | 0.18366 | 0.04584 | 85.65% | 89.66% |
| KNeighborsClassifier   | 0.04706 | **0.07025** | 0.21057 | 0.05842 | 80.39% | 84.91% |
| DecisionTreeClassifier | 0.03301 | **0.06617** | 0.17386 | 0.04398 | 86.17% | 86.40% |

As the prediction is a binary label (meaning <1), squaring the output makes the error smaller, so MAE should probably be analyzed instead of MSE.

These are some good results. 85% accuracy is probably the best we can expect from inconsistent datasets like this (meaning two cards could do identical things but have different special types). I'm not sure what to do for Pendulum Monsters, but I figured also checking the second prediction is the closest I could get to handling that case.

DecisionTreeClassifier had the best results without taking as long as SVC. Then using it to experiment with, I found it got most of the protagonists' [signature cards](https://yugipedia.com/wiki/Signature_card) correct, struggling mainly with Xyz and Link Monsters.

I also tested the classifiers without "Regular", plus having distinct Normal and Effect types, and the results were poor. They managed >95% accuracy, which isn't even an overfitting problem but was simply because those are the most common types. "Effect" means it has an Effect and "Normal" means it doesn't, so a model predicting those two as its top predictions would get 100% accuracy. That made me redo this whole analysis and create the "Regular" special type.

## Future possibilities

Although it was fun to try to predict Yu-Gi-Oh! cards, it's hard to get any real results on just the cards. 

For the banned cards analysis, the problem was the dataset was so unbalanced, with only ~1.6% of the cards having a restriction. Maybe [SMOTE (Synthetic Minority Over-sampling Technique)](https://en.wikipedia.org/wiki/Synthetic_minority_oversampling_technique) could be useful for generating sythetic banned cards, or sampling with replacement to force more banned cards into the dataset. Another idea is using PolynomialFeatures on `CardLimit` (or generating it manually) to really weight unrestricted cards very differently from restricted cards.

For the Monster special type analysis, the results were good, but Pendulum Monsters make it difficult to properly evaluate the model's quality. The Pendulum special type might have to be removed altogether, or predicted separately.  But also Link Monsters are very weird with their lack of Level and DEF, so maybe Link Monsters should be removed completely or Level & DEF should be ignored.

I have more ideas for what to predict with this dataset, but I believe the results will be uninteresting. Predicting the Spell/Trap Property would be similar to Monster special type, except the Spell/Trap dataset would need to be split because Spells and Traps have different Properties (there are no Ritual, Quick-Play, or Field Trap cards, and there usually aren't Equip Trap cards). Going further, the Monsters & Spells/Traps could be combined into one dataset to predict whether the card is a Monster or Spell/Trap, but that would be a dataset of only bools and feel boring.

I think it would be useful if the date the card was introduced was added, as earlier cards are more likely to be banned (see [Monster Reborn](https://yugipedia.com/wiki/Monster_Reborn), [Mystical Space Typhoon](https://yugipedia.com/wiki/Mystical_Space_Typhoon), [Pot of Greed](https://yugipedia.com/wiki/Pot_of_Greed), [Megamorph](https://yugipedia.com/wiki/Megamorph), [Mirror Force](https://yugipedia.com/wiki/Mirror_Force), and [Raigeki](https://yugipedia.com/wiki/Raigeki) to name a few). At least the cards are separated by card pack, so it would be possible to use the card pack's release date with some effort. However, ban lists change over time, thus there's room for predicting the ban status for a given time period.

As for what other models try, there's not much. Ensemble techniques like random forests and neural networks are about it. Neural networks would be overkill for this situation. If you want to experiment, feel free to use these notebooks as a base to build on.
