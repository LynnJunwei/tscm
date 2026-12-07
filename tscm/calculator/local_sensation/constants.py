# -*- coding: utf-8 -*-

COEFFICIENT = {
    "Head": {
        "C1_cool": 0.38, "C1_warm": 3.96,
        "K1_cool": 0.18, "K1_warm": 0.18,
        "C21": 543, "C22": 90,
        "C3": 0,
    },
    "Face": {
        "C1_cool": 0.15, "C1_warm": 0.7,
        "K1_cool": 0.1, "K1_warm": 0.1,
        "C21": 37, "C22": 105,
        "C3": -2289,
    },
    "Breath": {
        "C1_cool": 0.1, "C1_warm": 0.6,
        "K1_cool": 0.2, "K1_warm": 0.2,
        "C21": 68, "C22": 741,
        "C3": 0,
    },
    "Neck": {
        "C1_cool": 0.4, "C1_warm": 1.25,
        "K1_cool": 0.15, "K1_warm": 0.15,
        "C21": 173, "C22": 217,
        "C3": 0,
    },
    "Chest": {
        "C1_cool": 0.35, "C1_warm": 1,
        "K1_cool": 0.1, "K1_warm": 0.1,
        "C21": 39, "C22": 136,
        "C3": -2135,
    },
    "Back": {
        "C1_cool": 0.3, "C1_warm": 1,
        "K1_cool": 0.1, "K1_warm": 0.1,
        "C21": 88, "C22": 192,
        "C3": -4054,
    },
    "Pelvis": {
        "C1_cool": 0.2, "C1_warm": 0.4,
        "K1_cool": 0.15, "K1_warm": 0.15,
        "C21": 75, "C22": 137,
        "C3": -5053,
    },
    "LUpperArm": {
        "C1_cool": 0.29, "C1_warm": 0.4,
        "K1_cool": 0.1, "K1_warm": 0.1,
        "C21": 156, "C22": 167,
        "C3": 0,
    },
    "LLowerArm": {
        "C1_cool": 0.3, "C1_warm": 0.7,
        "K1_cool": 0.1, "K1_warm": 0.1,
        "C21": 144, "C22": 125,
        "C3": 0,
    },
    "LHand": {
        "C1_cool": 0.2, "C1_warm": 0.45,
        "K1_cool": 0.15, "K1_warm": 0.15,
        "C21": 19, "C22": 46,
        "C3": 0,
    },
    "RUpperArm": {
        "C1_cool": 0.29, "C1_warm": 0.4,
        "K1_cool": 0.1, "K1_warm": 0.1,
        "C21": 156, "C22": 167,
        "C3": 0,
    },
    "RLowerArm": {
        "C1_cool": 0.3, "C1_warm": 0.7,
        "K1_cool": 0.1, "K1_warm": 0.1,
        "C21": 144, "C22": 125,
        "C3": 0,
    },
    "RHand": {
        "C1_cool": 0.2, "C1_warm": 0.45,
        "K1_cool": 0.15, "K1_warm": 0.15,
        "C21": 19, "C22": 46,
        "C3": 0,
    },
    "LThigh": {
        "C1_cool": 0.2, "C1_warm": 0.29,
        "K1_cool": 0.11, "K1_warm": 0.11,
        "C21": 151, "C22": 263,
        "C3": 0,
    },
    "LLeg": {
        "C1_cool": 0.3, "C1_warm": 0.4,
        "K1_cool": 0.1, "K1_warm": 0.1,
        "C21": 206, "C22": 212,
        "C3": 0,
    },
    "LFoot": {
        "C1_cool": 0.25, "C1_warm": 0.26,
        "K1_cool": 0.15, "K1_warm": 0.15,
        "C21": 109, "C22": 162,
        "C3": 0,
    },
    "RThigh": {
        "C1_cool": 0.2, "C1_warm": 0.29,
        "K1_cool": 0.11, "K1_warm": 0.11,
        "C21": 151, "C22": 263,
        "C3": 0,
    },
    "RLeg": {
        "C1_cool": 0.3, "C1_warm": 0.4,
        "K1_cool": 0.1, "K1_warm": 0.1,
        "C21": 206, "C22": 212,
        "C3": 0,
    },
    "RFoot": {
        "C1_cool": 0.25, "C1_warm": 0.26,
        "K1_cool": 0.15, "K1_warm": 0.15,
        "C21": 109, "C22": 162,
        "C3": 0,
    },
}

MEAN_SKIN_WEIGHTS = {
    3: {
        "Chest": 0.5,
        "Leg": 0.36,
        "LowerArm": 0.14,
    },
    4: {
        "Chest": 0.3,
        "UpperArm": 0.3,
        "Thigh": 0.2,
        "Leg": 0.2,
    },
    7: {
        "Head": 0.07,
        "Pelvis": 0.35,
        "LowerArm": 0.14,
        "Hand": 0.05,
        "Thigh": 0.19,
        "Leg": 0.13,
        "Foot": 0.07,
    },
    8: {
        "Head": 0.07,
        "Chest": 0.175,
        "Back": 0.175,
        "UpperArm": 0.07,
        "LowerArm": 0.07,
        "Hand": 0.05,
        "Thigh": 0.19,
        "Leg": 0.2,
    },
}
