from flask import Flask, jsonify

app = Flask(__name__)

calculation_history = []

@app.route('/add', methods=['POST'])
def add_calculation():
    data = request.get_json()
    calculation = {'expression': data['expression'], 'result': data['result']}
    calculation_history.append(calculation)
    return jsonify({'status': 'success', 'message': 'Calculation added to history'}),

@app.route('/history', methods=['GET'])
def get_history():
    return jsonify(calculation_history),

if __name__ == '__main__':
    app.run(debug=True)