from flask import Flask, render_template, request, jsonify

import random
import json
import pickle
import numpy as np
import nltk

from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model

lemmatizer = WordNetLemmatizer()

# Load files
intents = json.loads(open('INTENTS.json', encoding='utf-8').read())

words = pickle.load(open('words.pkl', 'rb'))
classes = pickle.load(open('classes.pkl', 'rb'))

model = load_model('chatbotmodel.h5')

app = Flask(__name__)

# Clean sentence
def clean_up_sentence(sentence):

    sentence_words = nltk.word_tokenize(sentence)

    sentence_words = [
        lemmatizer.lemmatize(word.lower())
        for word in sentence_words
    ]

    return sentence_words

# Convert words into numbers
def bag_of_words(sentence):

    sentence_words = clean_up_sentence(sentence)

    bag = [0] * len(words)

    for w in sentence_words:
        for i, word in enumerate(words):

            if word == w:
                bag[i] = 1

    return np.array(bag)

# Predict class
def predict_class(sentence):

    bow = bag_of_words(sentence)

    res = model.predict(np.array([bow]))[0]

    ERROR_THRESHOLD = 0.25

    results = [
        [i, r] for i, r in enumerate(res)
        if r > ERROR_THRESHOLD
    ]

    results.sort(key=lambda x: x[1], reverse=True)

    return_list = []

    for r in results:

        return_list.append({
            'intent': classes[r[0]],
            'probability': str(r[1])
        })

    return return_list

# Get chatbot response
def get_response(intents_list, intents_json):

    if len(intents_list) == 0:
        return "Sorry, I don't understand."

    tag = intents_list[0]['intent']

    list_of_intents = intents_json['intents']

    for i in list_of_intents:

        if i['tag'] == tag:

            result = random.choice(i['responses'])
            break

    return result

# Home Page
@app.route("/")
def home():
    return render_template("index.html")

# Chat API
@app.route("/get", methods=["POST"])
def chatbot_response():

    user_message = request.json["message"]

    ints = predict_class(user_message)

    response = get_response(ints, intents)

    return jsonify({
        "reply": response
    })

if __name__ == "__main__":
    app.run(debug=True)