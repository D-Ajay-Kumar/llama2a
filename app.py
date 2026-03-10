from flask import Flask, request, jsonify

app = Flask(__name__)

# Define a simple in-memory storage for history
history = []

@app.route('/calculate', methods=['POST'])
def calculate():
    data = request.get_json()
    result = data['a'] + data['b']  # Example calculation
    return jsonify({'result': result})

@app.route('/history', methods=['GET'])
def get_history():
    return jsonify(history)

@app.route('/clear', methods=['POST'])
def clear_data():
    history.clear()
    return '', 204

if __name__ == '__main__':
    app.run(debug=True)