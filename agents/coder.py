from flask import Flask, request
import json

app = Flask(__name__)

@app.route('/calculate', methods=['POST'])
def calculate():
    data = request.get_json()
    if 'operation' not in data or 'parameters' not in data:
        return json.dumps({'error': 'Missing operation or parameters'}), 400

    operation = data['operation']
    params = data['parameters']

    try:
        result = perform_operation(operation, params)
        return json.dumps({'result': result}),
    200
    except ValueError as e:
        return json.dumps({'error': str(e)}),
    400
    except KeyError as e:
        return json.dumps({'error': 'Invalid operation'}), 400

def perform_operation(op, params):
    if op == 'add':
        return sum(params)
    elif op == 'subtract':
        if len(params) != 2:
            raise ValueError('Subtraction requires two parameters')
        return params[0] - params[1]
    else:
        raise ValueError('Invalid operation')
