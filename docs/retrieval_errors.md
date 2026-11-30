# Retrieval error analysis (#17)

We looked at the test claims where retrieval failed, using the hybrid retriever (R3) and
`data/pairs/retrieved_test_hybrid.jsonl`. A claim counts as a miss when the top 5 sentences
don't contain a full gold evidence set. To reproduce:

    python scripts/12_retrieval_errors.py --pairs data/pairs/retrieved_test_hybrid.jsonl --n 50

## All misses

3,361 of the 13,332 SUPPORTS and REFUTES claims are misses (25%). The script puts each one in a
group based on what happened to the gold pages:

| Group                                            | Misses | Share |
| ------------------------------------------------ | ------ | ----- |
| Gold page title isn't in the claim               | 1,594  | 47%   |
| Right page found, but the sentence ranked too low | 937   | 28%   |
| Evidence needs two pages, only one was found     | 728    | 22%   |
| Title is in the claim, but the page wasn't kept  | 102    | 3%    |

In 777 of the misses (23%) we still got at least one of the gold sentences. FEVER only counts
the full set, so in some of these the model may still have enough to go on.

## 50 misses checked by hand

We took a random sample of 50 (seed 42) and wrote down the main reason for each one.

| Reason                                              | Count | Examples                                     |
| --------------------------------------------------- | ----- | -------------------------------------------- |
| Name has many pages and we picked the wrong one     | 14    | Annie (2014 film), Scandal (band), Bones (TV series) |
| Right page, but the sentence ranked too low         | 12    | Psych, Camden (New Jersey), Vatican City     |
| Needs a second page the claim doesn't name          | 12    | Finding Dory and Andrew Stanton, Raees and Mahira Khan |
| Claim says "(film)" but we ignored it               | 4     | Goosebumps (film), Dreamer (2005 film)       |
| Title has a small word like "for", "a" or "The"    | 3     | The Concert for Bangladesh, I Kissed a Girl  |
| Name is misspelled in the claim                     | 3     | Uta Hagan, Mellila, Phillip Glass            |
| Other                                               | 2     | Sean Penn, Web applications                  |

Some notes:

- The most common problem is names with lots of pages. Annie, Bones and Scandal each have a
  dozen pages like "Annie (2014 film)", and we only keep one page per name, so we often keep
  the wrong one.
- Twelve claims need a second page that is only described, not named, like "an American
  screenwriter" or "a Pakistani actress". We would have to follow links from the first page to
  get these. In 5 of them we did find the first gold sentence.
- Two of the problems are easy to fix. If a claim already says "(film)", we could match that
  page directly. And titles with small words like "for" or "a" get missed because we only look
  at capitalized words. That's 7 of the 50.
- Misspelled names would need fuzzy matching, but there were only 3.
- A couple aren't really retrieval mistakes. Sean Penn's gold evidence is 5 to 7 sentences, so
  it can never fit in the top 5. For Robert Zemeckis, the sentence we found does answer the
  claim, it just isn't the one that was annotated.

## All 50 claims

| #  | Claim (shortened)                                    | Reason              |
| -- | ---------------------------------------------------- | ------------------- |
| 1  | Linkin Park has only released one album              | Sentence too low    |
| 2  | Destruction of the World Trade Center ...            | Wrong page          |
| 3  | Goosebumps (film) is written by William Goldman      | Ignored "(film)"    |
| 4  | The Monster is a work of music by an American rapper | Wrong page          |
| 5  | Jewell worked with other artists                     | Wrong page          |
| 6  | Henry VIII (TV serial) stars an actor                | Second page         |
| 7  | Camden, New Jersey is a village                      | Sentence too low    |
| 8  | The Concert for Bangladesh was attended by ...       | Small word in title |
| 9  | Uta Hagan died on January 14th, 2004                 | Misspelled          |
| 10 | Basildon has connections                             | Sentence too low    |
| 11 | Sledgehammer was first performed live in Canada      | Wrong page          |
| 12 | Annie is a only a painting                           | Wrong page          |
| 13 | Adidas is only Irish                                 | Sentence too low    |
| 14 | Dreamer (2005 film) was directed by ...              | Ignored "(film)"    |
| 15 | The Raven (2012 film) was released in Ireland ...    | Ignored "(film)"    |
| 16 | Vatican City has yet to be established               | Sentence too low    |
| 17 | Psych is a drama and comedy that aired in 2004       | Sentence too low    |
| 18 | Derek Hough barely starred in Make Your Move         | Sentence too low    |
| 19 | The Pelican Brief is a 1993 Supreme Court decision   | Wrong page          |
| 20 | Brick (film) is an American adventure film           | Ignored "(film)"    |
| 21 | Tinker Tailor Soldier Spy only stars Adam Sandler    | Wrong page          |
| 22 | Sledgehammer was first performed live in 2011        | Wrong page          |
| 23 | Chris Mullin played with a team                      | Second page         |
| 24 | Pharrell Williams does not play drums                | Sentence too low    |
| 25 | Scandal is a band                                    | Wrong page          |
| 26 | I Kissed a Girl is a horse                           | Small word in title |
| 27 | The Tenth Doctor appears in Journey's End            | Small word in title |
| 28 | The Premier League Asia Trophy ... every two years   | Sentence too low    |
| 29 | Gaius Julius Caesar only was the mother of ...       | Wrong page          |
| 30 | Benjamin Franklin was a spokesman                    | Sentence too low    |
| 31 | Road House is a movie                                | Wrong page          |
| 32 | Don Hall is American                                 | Wrong page          |
| 33 | Ekta Kapoor worked on an Indian soap opera ...       | Second page         |
| 34 | Temple Grandin was directed by a person              | Second page         |
| 35 | None of the actors in Men in Black II were born ...  | Second page         |
| 36 | The Indian National Congress was founded only ...    | Second page         |
| 37 | Finding Dory was written by anyone but an American   | Second page         |
| 38 | Mellila is a German city                             | Misspelled          |
| 39 | Python features manual memory management             | Wrong page          |
| 40 | Sean Penn has acted in 13 films                      | Other               |
| 41 | Robert Zemechkis has failed to make movies ...       | Sentence too low    |
| 42 | Simon Cowell was not a part of a reality show        | Second page         |
| 43 | Raees (film) stars no Pakistani actresses            | Second page         |
| 44 | There are no ... works created by Phillip Glass      | Misspelled          |
| 45 | Nicholas Brody only appears on basic cable           | Second page         |
| 46 | The Cry of the Owl is based on a book by ...         | Second page         |
| 47 | Web applications generate dynamic web pages          | Other               |
| 48 | The current President of Lockheed Martin is female   | Second page         |
| 49 | Mick Thomson is a guitarist                          | Sentence too low    |
| 50 | Bones is a work                                      | Wrong page          |
