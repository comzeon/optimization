import numpy as np
from flask import Flask, request, render_template, Response, jsonify
import json

from functor import Demo, Ackley, Schaffer, Functor, DemoAddSin
from optimizer import *

app = Flask(__name__)


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


# app.json_encoder = NumpyEncoder

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state", methods=["GET"])
def get_state():
    iter_index = int(request.args.get("iteration", 0))
    n_steps = int(request.args.get("n_steps", 5))

    if iter_index < 0 or iter_index >= optimizer.max_iter:
        state = None
    else:
        state = {
                    "current": {
                        "position": optimizer.positions[iter_index],
                        "gradient": optimizer.gradients[iter_index],
                        "value": optimizer.values[iter_index]
                    },
                    "previous": optimizer.positions[max(0, iter_index - n_steps):iter_index],
                    "next": optimizer.positions[iter_index + 1:min(optimizer.max_iter, iter_index + 1 + n_steps)]
                }

    if state is None:
        return jsonify({"error": "Invalid iteration index"}), 400
    return Response(
        json.dumps(state, cls=NumpyEncoder),
        content_type="application/json"
    )


@app.route("/api/contour", methods=["GET"])
def get_contour():
    x = np.linspace(-5, 5, 100)
    y = np.linspace(-5, 5, 100)
    X, Y = np.meshgrid(x, y)
    Z = objective.value(X, Y)
    return Response(
        json.dumps({
            "x": x.tolist(),
            "y": y.tolist(),
            "z": Z.tolist()
        }, cls=NumpyEncoder),
        content_type="application/json"
    )


if __name__ == "__main__":
    initial = None
    initial = (4, -4)
    # initial = (4.7, -0.35)
    # initial = (4.6, -2.77)
    # initial = (3.68, 0.45)
    objective = DemoAddSin()
    # optimizer = GradientDescentWithFixedStep(objective, initial=initial, step=0.8,
    #                                          stop_criteria=[StopCriteria.MAX_ITER, StopCriteria.FUNC_CHANGE])
    # optimizer = GradientDescentWithWolfe(objective, initial=initial, c1=0.4, c2=0.42, armijo_max_iter=5, alpha_init=0.8,
    #                                      stop_criteria=[StopCriteria.MAX_ITER, StopCriteria.FUNC_CHANGE])
    # optimizer = GradientDescentWithLinearDecayStep(objective, initial=initial, step=0.5)
    # optimizer = NewtonWithFixedStep(objective, step=1)
    # optimizer = NewtonWithLinearDecayStep(objective, step=1, initial=(-2.87, 0))
    # optimizer = NewtonWithFixedStep(objective, step=0.5)
    # optimizer = NewtonWithWolfe(objective, initial=initial, stop_criteria=[StopCriteria.MAX_ITER, StopCriteria.FUNC_CHANGE])
    # optimizer = GradientDescentWithWolfe(objective, alpha_init=0.5, c2=0.9)
    # optimizer = GradientDescentWithStrongWolfe(objective, alpha_init=1, c1=0.1, c2=0.9)
    # optimizer = GradientDescentWithArmijo(objective, alpha_init=1)
    # optimizer = BFGSWithFixedStep(objective, step=1)
    # optimizer = BFGSWithLinearDecayStep(objective, step=0.1)
    # optimizer = BFGSWithArmijo(objective, alpha_init=1, armijo_max_iter=5, c1=1e-3)
    # optimizer = BFGSWithWolfe(objective, initial=initial, alpha_init=1, armijo_max_iter=5,
    #                           stop_criteria=[StopCriteria.MAX_ITER, StopCriteria.FUNC_CHANGE])
    # optimizer = BFGSWithStrongWolfe(objective, alpha_init=1)
    optimizer = TrustRegionBFGS(objective, trust_region_radius=5, initial=initial,
                                stop_criteria=[StopCriteria.MAX_ITER, StopCriteria.GRADIENT_NORM])
    optimizer.run()
    app.run(debug=True, port=8207)
