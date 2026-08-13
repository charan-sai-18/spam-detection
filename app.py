from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load models
spam_model = joblib.load('models/spam_model.pkl')
vectorizer = joblib.load('models/vectorizer.pkl')

# Dummy phishing result (beginner version)
# We only demonstrate prediction using simple URL rules.
# Real feature extraction can be added later.

@app.route('/', methods=['GET', 'POST'])
def home():
    spam_result = None
    phishing_result = None

    if request.method == 'POST':

        # SMS detection
        if 'sms' in request.form:
            sms = request.form['sms']
            vec = vectorizer.transform([sms])
            pred = spam_model.predict(vec)[0]
            prob = spam_model.predict_proba(vec)[0][pred]

            spam_result = {
                'text': sms,
                'label': '🚨 SPAM' if pred == 1 else '✅ NOT SPAM',
                'prob': round(prob * 100, 2)
            }

        # URL detection (simple beginner rules)
        if 'url' in request.form:
            url = request.form['url'].lower()

            suspicious = (
                '@' in url or
                len(url) > 50 or
                url.count('.') > 3 or
                'login' in url or
                'verify' in url or
                'secure' in url
            )

            phishing_result = {
                'url': url,
                'label': '🚨 PHISHING' if suspicious else '✅ SAFE'
            }

    return render_template(
        'index.html',
        spam_result=spam_result,
        phishing_result=phishing_result
    )

if __name__ == '__main__':
    app.run(debug=True)