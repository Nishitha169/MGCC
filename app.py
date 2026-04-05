import os
import numpy as np
import math
import librosa
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load the pre-trained model
model = load_model('my_model2.h5')

# Define the mapping for genre labels (you may adjust this according to your dataset)
genre_mapping = {
    0: 'Reggae',
    1: 'Disco',
    2: 'Rock',
    3: 'Country',
    4: 'Blues',
    5: 'Jazz',
    6: 'Hip-Hop',
    7: 'Metal',
    8: 'Pop',
    9: 'Classical'
}


def predict_genre(audio_path):
    SAMPLE_RATE = 22050
    TRACK_DURATION = 30  # measured in seconds
    SAMPLES_PER_TRACK = SAMPLE_RATE * TRACK_DURATION
    num_segments = 10
    num_mfcc = 13
    n_fft = 2048
    hop_length = 512
    samples_per_segment = int(SAMPLES_PER_TRACK / num_segments)
    num_mfcc_vectors_per_segment = math.ceil(samples_per_segment / hop_length)

    signal, sample_rate = librosa.load(audio_path, sr=SAMPLE_RATE)

    mfccs = []

    for d in range(num_segments):
        start = samples_per_segment * d
        finish = start + samples_per_segment

        mfcc = librosa.feature.mfcc(y=signal[start:finish], sr=sample_rate, n_mfcc=num_mfcc, n_fft=n_fft,
                                    hop_length=hop_length)
        mfcc = mfcc.T

        if len(mfcc) == num_mfcc_vectors_per_segment:
            mfccs.append(mfcc.tolist())

    mfcc_array = np.array(mfccs)
    mfcc_array = mfcc_array[..., np.newaxis]
    transposed_array = np.transpose(mfcc_array, (3, 1, 2, 0))
    transposed_array = transposed_array[..., 0]
    reshaped_array = np.expand_dims(transposed_array, axis=0)
    final_input = np.transpose(reshaped_array, (0, 2, 3, 1))

    prediction = model.predict(final_input)
    predicted_index = np.argmax(prediction, axis=1)
    predicted_genre = genre_mapping.get(predicted_index[0], 'Unknown')

    return predicted_genre


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', error='No file part')

        file = request.files['file']

        if file.filename == '':
            return render_template('index.html', error='No selected file')

        if file:
            audio_path = 'temp.wav'
            file.save(audio_path)
            predicted_genre = predict_genre(audio_path)
            return render_template('index.html', predicted_genre=predicted_genre)

    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True)
