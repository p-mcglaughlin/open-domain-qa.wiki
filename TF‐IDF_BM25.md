# Keyword Matching (TF-IDF)
Many early QA works leveraged classical IR techniques that were developed through decades of research and real world use. These traditional, non-machine learning based approaches rely on keyword matching. Intuitively, we find documents that frequently use the words appearing in the user's query, and give more weight (importance) to rarer words. These methods are referred to as term frequency - inverse document frequency ([TF-IDF](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)).

<details>
<summary>Motivating example:</summary>
Consider the following documents and user query.

> Document 1: Alice's best friend is Bob. She loves Mexican food. Cats are her favorite animal.

> Document 2: Bob has a best friend named Alice. His favorite food is pizza. Bob likes anime.

> Query: Who's favorite food is Mexican?

There is no exact match for the phrase 'favorite food is Mexican'. Instead, we check if individual query terms (words) are present in a document, regardless of their order. This is called a bag-of-words model. Document 1 uses the query key words: **is**, **Mexican**, **food**, **favorite**. Document 2 uses: **is**, **favorite**, **food**. 

How do we determine which of these matching terms are most important? The TF-IDF technique uses two heuristics:
- ***H1***. The more frequently a word appears in a document, the more likely it is to be an important, e.g., a document that mentions tacos 50 times is probably about tacos (or at least closely related).
- ***H2***. Specific terms (like **Mexican**) are probably more important in determining relevance than generic ones (like **is**). Therefore, rarer words (occurring if fewer documents) should be given more weight.

In the above example, the terms: **is**, **favorite**, and **food**; occur in both documents with same frequency, so they don't provide much guidance as to which is more relevant. However, the term **Mexican** only appears in Document 1. Since this term is rare (more specific), it should be given more weight. Then, Document 1 is more relevant to the query.
</details>

TF-IDF provides a way to weight each term $t$ in a document $d$: 
- **Term frequency** -
  
$$tf(t,d) = \text{ number of times } t \text{ occurs in } d.$$ 

- **Inverse document frequency** - A weighting factor that increases with the rarity of term $t$ across all documents. Let $N$ be the number of documents, and $n(t)$ be the number documents that contain $t$. The inverse document frequency is:

$$idf(t) = \log\bigg(\frac{N}{n(t)}\bigg).$$
- **Term Weight** - $$tf(t,d)\times idf(t).$$

Observe that if the number of documents containing the term $t$ is small: $n(t) \ll N$, then $idf(t)$ is large. Conversely, if term $t$ is common: $n(t) \approx N$, then $idf(t) \approx 0$.

*Note:* There is a hand-wavy theoretical connection to [information theory](https://en.wikipedia.org/wiki/Information_theory) to justify the $\log$ in the $idf(t)$ formula, but in practice it just helps to limit the significance we can assign to any individual term.

*Note:* Common words like: a, the, is; are called [stop words](https://en.wikipedia.org/wiki/Stop_word). In some applications they are removed, but since they occur in nearly every document their $idf(t)$ weight will be nearly zero.

*Note:* TF-IDF algorithms are also referred to as full-text search or lexical search.

# BM25
TF-IDF is really more a family of algorithms with many [variations](https://nlp.stanford.edu/IR-book/html/htmledition/variant-tf-idf-functions-1.html) on the exact form of $tf$ and $idf$. The Best Matching 25 (BM25) is a TF-IDF like ranking function designed to address some of common issues with the original algorithm. Namely,
* TF-IDF can favor documents that use one particular keyword many times, rather than matching multiple keywords in the query.
* Long documents may use keywords many times (simply because they are long), even though they are not the subject of the document.

The BM25 score for document $d$ given query $q = \{t_1, \dots, t_k \}$ is:

$$ \text{score}(q,d) = \sum_{t\in q} idf(t) \times \frac{tf(t,d) \times (k+1)}{tf(t,d)+k\bigg(1-b+b\times \frac{\text{doc len}}{\text{avg doc len}}\bigg)},$$

where $k$ and $b$ are tunable parameters that can improve search performance. The Elasticsearch documentation contains a detailed [overview of these variables](https://www.elastic.co/blog/practical-bm25-part-2-the-bm25-algorithm-and-its-variables). Roughly, 
* $k$ determines the term saturation - a large value of $k$ decreases the marginal contribution of repeating a term. 
* Increasing $b$ penalizes longer documents, and boosts relevance of shorter documents.

# Advantages
Unsurprisingly, BM25 works well when queries use the same wording as the documents. This happens more frequently when there is standardized terminology, e.g., in medical, legal, or financial documents, or within a specific company's logs.

Some general advantages of using BM25:
* Simple and intuitive approach makes it easy to understand why documents are considered more relevant to a query.
* The method was first proposed in the 1970's and has been used in production settings for decades. As such, there is an enormous amount of resources: research, textbooks, blog posts, youtube videos, etc; to help with implementation details and tricks to improve search performance.
* Related to the above, there are a number good open source implementations:
    - The Wikipedia search api: https://www.mediawiki.org/wiki/API:Search.
    - Python packages: bm25s and rank_bm25, allow for small scale local tests without the need to setup a database.
    - Production ready open source implementations: [Apache Solr](https://solr.apache.org/) and [OpenSearch](https://opensearch.org/).

Some advantages of BM25 over vector embeddings:
* Building an index is fast and typically requires less memory than embeddings.
* Doesn't require a model or service to generate embeddings.

# Disadvantages
Below we provide a few examples to illustrate some of the difficulty using BM25 in the ODQA setting.
 
## Word ordering
The bag-of-words approach might be overly simplistic; sometimes word order matters. For example, a search for 'San Jose earthquakes' probably refers to a soccer team, while 'earthquakes San Jose' might mean earthquakes that affected San Jose. Search engines allow for phrase matching using [positional indexes](https://nlp.stanford.edu/IR-book/html/htmledition/positional-postings-and-phrase-queries-1.html). While this resolves the simple phrase matching problem in 'San Jose earthquakes', it is not a complete solution to 'understanding' user queries.

## Synonyms
In some specialized settings, we expect queries to use similar phrasing as the documents, but this assumption is not valid in ODQA. The system should answer questions about anything. Consider the following query:

> Question: Who is the bad guy in the Lord of the Rings?

Obviously, English speakers know that 'bad guy' is synonymous with villain or antagonist, but BM25 can not directly match keywords. Most implementations allow users to define specific synonyms. While this works for specialized settings, e.g., in financial documents 'overnight rate' = 'fed funds rate', we can not define synonyms for *any* topic a user might ask about.

A related problem, authors might write articles using specific synonyms that make QA tasks difficult. Consider the innocuous pub quiz question:

> Question: In what year did Oppenheimer with the Academy Award for Best Picture?

A excerpt from the most relevant article according to BM25:

> ... Oppenheimer was nominated for thirteen awards at the ***96th Academy Awards*** and won seven, including Best Picture ...

This passage alone does not provide enough information. The system would need to know that 96th Academy Awards took place in 2024. This example is less of problem with BM25 (or even IR), but it does demonstrate a potential challenge in building an ODQA system.

<details>
<summary>The complete passage</summary> 
> The recipient of many accolades, ***Oppenheimer*** was nominated for thirteen ***awards*** at the 96th ***Academy Awards*** and ***won*** seven, including ***Best Picture***, ***Best*** Director (Nolan), ***Best*** Actor (Murphy), and ***Best*** Supporting Actor (Downey). It also ***won*** five Golden Globe ***Awards*** (including ***Best*** Motion ***Picture*** – Drama) and seven British ***Academy*** Film ***Awards*** (including ***Best*** Film), and was named one of the top 10 films of 2023 by the National Board of Review and the American Film Institute.

It is easy to see why the passage is the first result due to frequent use of query terms: academy, award, best, picture, and win/won. 

*Note:* Both mentions of Academy Awards in the Oppenheimer article refer to it as the 96th Academy Awards. 
</details>

## failing to understand the query

TF-IDF does not understand the meaning of a query. Consider a modified version of the earlier example with a new query:

    Document 1: Alice's best friend is Bob. She likes Mexican food. Cats are her favorite animal.
    
    Document 2: Bob has a best friend named Alice. His favorite food is pizza. Bob likes anime.

    Document 3: This text ensures that at least one document does not reference either person or use query terms.

    Query 1: Who's best friend is Bob?

Document 1 probably should be more relevant, it even contains the exact phrase 'best friend is Bob'. Notice that the terms: **best**, **friend**, **is**; occur in both Documents 1 and 2 with the same frequency. Thus, they contribute the same score to both documents. The 'tie breaking' term **Bob** occurs more freuqently in Document 2, so TF-IDF based algorithms deem it more relevant. 

In the QA context, we need to find specific portions of articles, say a paragraph, that potentially contain the answer to the user's query. This suggests indexing each paragraph of Wikipedia. However, traditional use cases for BM25 expect much longer documents, like an entire article. This means that default settings of a BM25 implementation might not be appropriate for the QA setting. Consider the following query, and the top paragraph returned by BM25:

> Question: What river runs through Paris?

> Top retrieved paragraph: Farm to Market Road 195 (FM 195) is located in Lamar and Red ***River*** counties. It ***runs*** from US 82 in ***Paris*** northeastward to SH 37 near Albion.

Note that through is a very common English word (a stop word) which means it has essentially no importance in TF-IDF type methods. As such, the retrieved passage contains all 'meaningful' keywords: river, runs, Paris. Further, this paragraph is considerably shorter than average length Wikipedia paragraph, which boosts its relevance in BM25. It may be useful to reduce $b$ to prevent prioritizing short documents when indexing individual paragraphs. 

Example
> Question: What is the name of Abraham Lincoln's wife?

> Top retrieved passage: During Thomas ***Lincoln***'s lifetime, he and his ***wife*** were not invited to ***Abraham***'s wedding and never met ***Abraham***'s ***wife*** or children. David Herbert Donald stated in his 1995 book ***Lincoln*** that "In all his published writings, and indeed, even in reports of hundreds of stories and conversations, he had not one favorable word to say about his father." ***Abraham***, did, however, ***name*** his fourth son Thomas, the choice of which, Donald speculates, "suggested that ***Abraham Lincoln***'s memories of his father were not all unpleasant – and perhaps hinted at guilt for not having attended his funeral."