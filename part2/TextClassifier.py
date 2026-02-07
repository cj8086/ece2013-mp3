# TextClassifier.py
# ---------------
# Licensing Information:  You are free to use or extend this projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to the University of Illinois at Urbana-Champaign
#
# Created by Dhruv Agarwal (dhruva2@illinois.edu) on 02/21/2019

"""
You should only modify code within this file -- the unrevised staff files will be used for all other
files and classes when code is run, so be careful to not modify anything else.
"""

from collections import Counter
import math


class TextClassifier(object):
    def __init__(self):
        """Implementation of Naive Bayes for multiclass classification

        :param lambda_mixture - (Extra Credit) This param controls the proportion of contribution of Bigram
        and Unigram model in the mixture model. Hard Code the value you find to be most suitable for your model
        """
        self.lambda_mixture = 0.0

    def fit(self, train_set, train_label):
        self.num_classes = max(train_label)
        self.class_counts = [0] * (self.num_classes + 1)

        # unigram stats
        self.word_counts = [Counter() for _ in range(self.num_classes + 1)]
        self.total_words = [0] * (self.num_classes + 1)
        vocab_uni = set()

        # bigram stats
        self.bigram_counts = [Counter() for _ in range(self.num_classes + 1)]
        self.total_bigrams = [0] * (self.num_classes + 1)
        vocab_bi = set()

        for words, label in zip(train_set, train_label):
            self.class_counts[label] += 1

            # unigrams
            uni_counter = Counter(words)
            self.word_counts[label].update(uni_counter)
            self.total_words[label] += sum(uni_counter.values())
            vocab_uni.update(uni_counter.keys())

            # bigrams
            bigrams = list(zip(words[:-1], words[1:]))
            bi_counter = Counter(bigrams)
            self.bigram_counts[label].update(bi_counter)
            self.total_bigrams[label] += sum(bi_counter.values())
            vocab_bi.update(bi_counter.keys())

        self.vocab_size = len(vocab_uni)
        self.bigram_vocab_size = len(vocab_bi)

        total_docs = len(train_label)
        self.log_priors = [
            math.log(c / total_docs) if c > 0 else float("-inf")
            for c in self.class_counts
        ]

    def predict(self, x_set, dev_label, lambda_mix=0.0):
        result = []

        # helper for stable log((1-l)a + l b)
        def log_mix(log_a, log_b, lam):
            if lam <= 0.0:
                return log_a
            if lam >= 1.0:
                return log_b
            # log-sum-exp of two terms
            m = max(log_a, log_b)
            return m + math.log(
                (1 - lam) * math.exp(log_a - m) + lam * math.exp(log_b - m)
            )

        for words, gold in zip(x_set, dev_label):
            uni_doc = Counter(words)
            bi_doc = Counter(zip(words[:-1], words[1:]))

            best_class, best_score = None, float("-inf")

            for c in range(1, self.num_classes + 1):
                if self.class_counts[c] == 0:
                    continue

                score = self.log_priors[c]

                # unigram log-likelihood
                denom_uni = self.total_words[c] + self.vocab_size
                logP_uni = 0.0
                for w, cnt in uni_doc.items():
                    num = self.word_counts[c].get(w, 0) + 1
                    logP_uni += cnt * math.log(num / denom_uni)

                # bigram log-likelihood
                denom_bi = self.total_bigrams[c] + self.bigram_vocab_size
                logP_bi = 0.0
                for bg, cnt in bi_doc.items():
                    num = self.bigram_counts[c].get(bg, 0) + 1
                    logP_bi += cnt * math.log(num / denom_bi)

                # mixture likelihood
                logP_mix = log_mix(logP_uni, logP_bi, lambda_mix)
                score += logP_mix

                if score > best_score:
                    best_score, best_class = score, c

            result.append(best_class)

        correct = sum(1 for p, g in zip(result, dev_label) if p == g)
        accuracy = correct / len(dev_label) if dev_label else 0.0
        return accuracy, result

    def top_features(self, k=20):
        """
        Returns the top-k tokens for each class based on frequency.
        :return: list where entry i is list of (word, count) for class i
        """
        return [wc.most_common(k) for wc in self.word_counts]
