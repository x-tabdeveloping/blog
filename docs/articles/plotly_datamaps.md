# Build your Custom WebGL Accelerated Datamaps with Plotly and Turftopic

I admire the Datamapplot Python package in many ways.
I have myself used their visualizations quite a few times, and for certain use cases, their package is an excellent choice.
All that being said, I have also experiences that when the number of data points exceeds a certain amount, their image generation can crash my computer, and the interactive plots can become unresponsive.
There are other aspects of these plots that I could not control unfortunately, so I decided that I would take matters to my own hands, sit down on my ass for a couple of hours, and battle it out: Write some Plotly code that can generate something that is close to the quality of Datamapplots, and allows me to fine-tune every aspect of these plots however I want them.

I have now used this recipe in production and it made it in to one of my publications, so I figured it would be worth sharing.
In the meanwhile you might also learn a thing or two about how to use Plotly effectively and how to produce those beautiful datamaps over task corpora without having to battle with BERTopic's output.

## The Dataset

You know it, you love it. We're going to use 20Newsgroups.
It's very easy to load using scikit-learn, and if you have done NLP, chances are, you are probably at least somewhat familiar with it.
You should also install these packages before we get to coding:

```bash
pip install turftopic plotly
```


```python
from sklearn.datasets import fetch_20newsgroups

ds = fetch_20newsgroups(
    subset="all",
    remove=("headers", "footers", "quotes"),
)
corpus = ds.data
```

## Finding categories

I will not go into to much detail about this, but we are going to use a topic model to discover the labels that are going to appear in the plot, and also to position the documents and topic labels.
You can find quite a bit of information about topic modelling [here](https://x-tabdeveloping.github.io/turftopic/), if you want to get into the weeds.

All you have to know for now, is that we will be using a model, called SensTopic, that can discover topics, and the number of topics in our dataset. It is going to return a matrix, that contains the prevalence of each topic in each document (the `document_topic_matrix`) and we will be able to extract keywords for each topic from the model.

```python
from turftopic import SensTopic

topic_model = SensTopic()
# Here we fit the model and extract the topics from the documents
# Depending on your hardware this might take 15-20 minutes,
# as the documents will be encoded with a transformer
document_topic_matrix = topic_model.fit_transform(corpus)

# We print what the model found for a sanity check.
topic_model.print_topics()
```
