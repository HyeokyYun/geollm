import os
from dotenv import load_dotenv # 추가

# 환경변수 로드 (가장 먼저 실행)
load_dotenv()

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import json
import openai
from openai import AzureOpenAI, OpenAI
import pandas as pd
import numpy as np
import re
from modules import *
from tqdm import tqdm
from pathlib import Path
import sys, traceback

from utils import query_gpt_openai, get_prompt_for_inference_in_context, random_selection_GRDP
import argparse
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression

# ---------------------------------------------------------
# Args
# ---------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument('--ccode', required=True, help='ccode', default='')
parser.add_argument('--ablation', required=False, help='ablation', default='')
parser.add_argument('--target_var', required=False, help='testing variable')
parser.add_argument('--model', required=False, help='llm model')
parser.add_argument('--csv', required=False, default=None,
                    help='explicit path to paragraph CSV; ')

args = parser.parse_args()

if args.ablation:
    ablation = '_' + args.ablation
else:
    ablation = ''

target_var = args.target_var
ccode = args.ccode
model = args.model

file_path_var = target_var
col_var = target_var
adm_offset = ''
iter_num = 10
iter_init_offset = 2
random_seed = list(range(iter_init_offset, iter_init_offset + iter_num))


# ---------------------------------------------------------
# LLM client setup
# ---------------------------------------------------------
endpoint = "https://geosee.cognitiveservices.azure.com/"
# 수정: 환경변수 사용
subscription_key = os.getenv("AZURE_SUBSCRIPTION_KEY")
api_version = "2025-04-01-preview"
azure_models = ['o4-mini','Llama-3.3-70B-Instruct']
openai_latest_models = ['gpt-5.1']
hf_models = ["meta-llama/Llama-3.3-70B-Instruct"]
model_tag = model.split('/')[-1]

if model in azure_models:
    client = AzureOpenAI(
        api_version=api_version,
        azure_endpoint=endpoint,
        api_key=subscription_key,
    )
elif model in openai_latest_models:
    client = OpenAI(
        # base_url="https://router.huggingface.co/v1",
        # 수정: 환경변수 사용
        api_key=os.getenv("OPENAI_API_KEY")
    )
else:
    client = OpenAI(
        base_url="https://router.huggingface.co/v1",
        # 수정: 환경변수 사용
        api_key=os.getenv("HF_API_KEY")
    )

prompt_version = '2'

# ---------------------------------------------------------
# Target description
# ---------------------------------------------------------
if target_var == 'GRDP':
    target_var_desc = 'regional GDP (in Million USD)'
elif target_var == 'population':
    target_var_desc = 'the population'
else:
    target_var_desc = target_var

# number of few-shot examples to draw per iteration

# ---------------------------------------------------------
# Model family helper
# ---------------------------------------------------------
def _family(name: str) -> str:
    n = name.lower()
    if 'llama' in n:
        return 'llama'
    if 'qwq' in n:
        return 'qwq'
    return 'gpt'

QWQ_COT = True

fam = _family(model)
if fam == 'llama':
    fewshot_target_question = (
        f"Infer {target_var_desc} from given location's description by utilizing multiple data aspects of given data "
        f"and including any additional information you have about the region on the given year. "
        f"Following are ground truths of other regions of {ccode}. "
        f"Do not show your reasoning process. Answer the numeric score only."
    )
else: 
    fewshot_target_question = (
        f"Infer {target_var_desc} from given location's description by utilizing multiple data aspects of given data "
        f"and including any additional information you have about the region on the given year. "
        f"Following are ground truths of other regions of {ccode}. "
        + ("Show your reasoning process.")
    )

# ---------------------------------------------------------
# Load paragraph CSV
# ---------------------------------------------------------
if args.csv:
    csv_path = Path(args.csv)
else:
    csv_path = Path(f"./extracted_paragraphs/{ccode}_{model_tag}_{target_var}_paragraph_output.csv")
base_name = csv_path.stem 
try:
    df = pd.read_csv(csv_path, dtype={'area_id': str})

except Exception as e:
    print(f"[fatal] failed to read CSV: {csv_path} :: {e}", file=sys.stderr)
    sys.exit(2)

# Fewshot GT
FEWSHOT_GPT_51 = [
("1 North_Hamgyong_Province cheongjin_2020", """Full address of the given location is cheongjin, North_Hamgyong_Province, PRK_4shot
Sum of nightlight intensity is 443.633
Average nightlight intensity is 0.623
The Residential area percentage and area estimated from satellite imagery are 0.9%, 1.5km²
The Agricultural area percentage and area estimated from satellite imagery are 3.2%, 5.5km²
The Factory area percentage and area estimated from satellite imagery are 0.3%, 0.6km²
The Commercial area percentage and area estimated from satellite imagery are 0.8%, 1.5km²
The Power station area percentage and area estimated from satellite imagery are 1.1%, 1.9km²
The Transportation area percentage and area estimated from satellite imagery are 9.8%, 17.0km²
Distance to the nearest airport is 265.7km
Distance to the nearest port is 229.8km
List of production facilities are 가축사육업, 금바위광산, 낙산광산(락산광산), 부윤광산, 삼해광산
Sum of NO₂ over the area is 0.02mol/m²
Sum of SO₂ over the area is 0.204mol/m²
Sum of CO over the area is 61.662mol/m²
Average land surface temperature is 8.6°C
Area of district of the given location is 172.9km²
The Mining area percentage and area estimated from satellite imagery are 33.5%, 57.9km²
The Sports area percentage and area estimated from satellite imagery are 1.0%, 1.7km²
The Religious area percentage and area estimated from satellite imagery are 4.4%, 7.6km²
The Water area percentage and area estimated from satellite imagery are 2.7%, 4.6km²
The Others area percentage and area estimated from satellite imagery are 39.5%, 68.3km²""",869.0),
("2 pyeongyang pyeongyang_2020","""Full address of the given location is pyeongyang, pyeongyang, PRK_4shot
Sum of nightlight intensity is 4282.333
Average nightlight intensity is 3.602
The Residential area percentage and area estimated from satellite imagery are 0.9%, 3.7km²
The Agricultural area percentage and area estimated from satellite imagery are 1.6%, 6.9km²
The Factory area percentage and area estimated from satellite imagery are 3.2%, 13.9km²
The Commercial area percentage and area estimated from satellite imagery are 5.2%, 22.5km²
The Power station area percentage and area estimated from satellite imagery are 4.2%, 18.3km²
The Transportation area percentage and area estimated from satellite imagery are 19.0%, 82.1km²
Distance to the nearest airport is 18.1km
Distance to the nearest port is 264.2km
List of production facilities are 가축사육업, 강동청년탄광, 고비탄광, 낙원영화관, 대동문영화관, 동평양대극장, 만수대예술극장, 모란봉극장, 봉화예술극장, 선교영화관, 조선4.26아동영화촬영소, 조선예술영화촬영소, 조선인민군4.25예술영화촬영소, 평양교예극장, 평양국제영화회관, 평양대극장
Sum of NO₂ over the area is 0.079mol/m²
Sum of SO₂ over the area is 0.381mol/m²
Sum of CO over the area is 97.552mol/m²
Average land surface temperature is 22.1°C
Area of district of the given location is 432.4km²
The Mining area percentage and area estimated from satellite imagery are 22.4%, 96.8km²
The Sports area percentage and area estimated from satellite imagery are 6.2%, 26.8km²
The Religious area percentage and area estimated from satellite imagery are 2.8%, 11.9km²
The Water area percentage and area estimated from satellite imagery are 6.4%, 27.7km²
The Others area percentage and area estimated from satellite imagery are 22.9%, 99.1km²""",6470.0),
 ("3 North_Hamgyong_Province rason_2020","""Full address of the given location is rason, North_Hamgyong_Province, PRK_4shot
Sum of nightlight intensity is 334.177
Average nightlight intensity is 0.352
The Residential area percentage and area estimated from satellite imagery are 0.3%, 0.5km²
The Agricultural area percentage and area estimated from satellite imagery are 2.2%, 3.2km²
The Factory area percentage and area estimated from satellite imagery are 0.9%, 1.3km²
The Commercial area percentage and area estimated from satellite imagery are 1.6%, 2.4km²
The Power station area percentage and area estimated from satellite imagery are 1.9%, 2.8km²
The Transportation area percentage and area estimated from satellite imagery are 9.1%, 13.3km²
Distance to the nearest airport is 191.1km
Distance to the nearest port is 155.9km
List of production facilities are 가축사육업
Sum of NO₂ over the area is 0.011mol/m²
Sum of SO₂ over the area is 0.109mol/m²
Sum of CO over the area is 31.441mol/m²
Average land surface temperature is 8.2°C
Area of district of the given location is 147.2km²
The Mining area percentage and area estimated from satellite imagery are 35.8%, 52.8km²
The Sports area percentage and area estimated from satellite imagery are 2.5%, 3.7km²
The Religious area percentage and area estimated from satellite imagery are 4.3%, 6.3km²
The Water area percentage and area estimated from satellite imagery are 2.6%, 3.8km²
The Others area percentage and area estimated from satellite imagery are 35.5%, 52.3km²""",359.0),
("4 North_Pyongan_Province shinuiju_2020","""Full address of the given location is shinuiju, North_Pyongan_Province, PRK_4shot
Sum of nightlight intensity is 2952.583
Average nightlight intensity is 4.17
The Residential area percentage and area estimated from satellite imagery are 1.7%, 2.6km²
The Agricultural area percentage and area estimated from satellite imagery are 7.0%, 10.5km²
The Factory area percentage and area estimated from satellite imagery are 1.3%, 2.0km²
The Commercial area percentage and area estimated from satellite imagery are 0.9%, 1.3km²
The Power station area percentage and area estimated from satellite imagery are 1.7%, 2.5km²
The Transportation area percentage and area estimated from satellite imagery are 9.1%, 13.7km²
Distance to the nearest airport is 146.1km
Distance to the nearest port is 198.0km
List of production facilities are 가축사육업, 도립극장, 신의주극장
Sum of NO₂ over the area is 0.006mol/m²
Sum of SO₂ over the area is 0.026mol/m²
Sum of CO over the area is 7.482mol/m²
Average land surface temperature is 14.4°C
Area of district of the given location is 150.3km²
The Mining area percentage and area estimated from satellite imagery are 18.7%, 28.2km²
The Sports area percentage and area estimated from satellite imagery are 2.9%, 4.3km²
The Religious area percentage and area estimated from satellite imagery are 2.6%, 3.9km²
The Water area percentage and area estimated from satellite imagery are 13.2%, 19.8km²
The Others area percentage and area estimated from satellite imagery are 37.4%, 56.2km²""",1027.0)
]

FEWSHOT_LLAMA_2020 = [
    ("1 North_Hamgyong_Province cheongjin_2020", """Full address of the given location is cheongjin, North_Hamgyong_Province, PRK_4shot
Sum of NO₂ over the area is 0.02mol/m²
Sum of SO₂ over the area is 0.204mol/m²
Sum of CO over the area is 61.662mol/m²
Average land surface temperature is 8.6°C
The Factory area percentage and area estimated from satellite imagery are 0.3%, 0.6km²
The Commercial area percentage and area estimated from satellite imagery are 0.8%, 1.5km²
Distance to the nearest port is 229.8km
Sum of nightlight intensity is 443.633
Average nightlight intensity is 0.623
Area of district of the given location is 172.9km²""", 869.0),
    ("2 pyeongyang pyeongyang_2020", """Full address of the given location is pyeongyang, pyeongyang, PRK_4shot
Sum of NO₂ over the area is 0.079mol/m²
Sum of SO₂ over the area is 0.381mol/m²
Sum of CO over the area is 97.552mol/m²
Average land surface temperature is 22.1°C
The Factory area percentage and area estimated from satellite imagery are 3.2%, 13.9km²
The Commercial area percentage and area estimated from satellite imagery are 5.2%, 22.5km²
Distance to the nearest port is 264.2km
Sum of nightlight intensity is 4282.333
Average nightlight intensity is 3.602
Area of district of the given location is 432.4km²""", 6470.0),
    ("3 North_Hamgyong_Province rason_2020", """Full address of the given location is rason, North_Hamgyong_Province, PRK_4shot
Sum of NO₂ over the area is 0.011mol/m²
Sum of SO₂ over the area is 0.109mol/m²
Sum of CO over the area is 31.441mol/m²
Average land surface temperature is 8.2°C
The Factory area percentage and area estimated from satellite imagery are 0.9%, 1.3km²
The Commercial area percentage and area estimated from satellite imagery are 1.6%, 2.4km²
Distance to the nearest port is 155.9km
Sum of nightlight intensity is 334.177
Average nightlight intensity is 0.352
Area of district of the given location is 147.2km²""", 359.0),
    ("4 North_Pyongan_Province shinuiju_2020", """Full address of the given location is shinuiju, North_Pyongan_Province, PRK_4shot
Sum of NO₂ over the area is 0.006mol/m²
Sum of SO₂ over the area is 0.026mol/m²
Sum of CO over the area is 7.482mol/m²
Average land surface temperature is 14.4°C
The Factory area percentage and area estimated from satellite imagery are 1.3%, 2.0km²
The Commercial area percentage and area estimated from satellite imagery are 0.9%, 1.3km²
Distance to the nearest port is 198.0km
Sum of nightlight intensity is 2952.583
Average nightlight intensity is 4.17
Area of district of the given location is 150.3km²""", 1027.0),
]

FEWSHOT_GPT_QWQ_2020 = [
    ("1 North_Hamgyong_Province cheongjin_2020", """Full address of the given location is cheongjin, North_Hamgyong_Province, PRK_4shot
Area of district of the given location is 172.9km²
Sum of nightlight intensity is 443.633
Average nightlight intensity is 0.623
Sum of NO₂ over the area is 0.02mol/m²
Sum of SO₂ over the area is 0.204mol/m²
Sum of CO over the area is 61.662mol/m²
Average land surface temperature is 8.6°C
The Factory area percentage and area estimated from satellite imagery are 0.3%, 0.6km²
The Commercial area percentage and area estimated from satellite imagery are 0.8%, 1.5km²
Distance to the nearest port is 229.8km
The Transportation area percentage and area estimated from satellite imagery are 9.8%, 17.0km²
The Power station area percentage and area estimated from satellite imagery are 1.1%, 1.9km²""", 869.0),
    ("2 pyeongyang pyeongyang_2020", """Full address of the given location is pyeongyang, pyeongyang, PRK_4shot
Area of district of the given location is 432.4km²
Sum of nightlight intensity is 4282.333
Average nightlight intensity is 3.602
Sum of NO₂ over the area is 0.079mol/m²
Sum of SO₂ over the area is 0.381mol/m²
Sum of CO over the area is 97.552mol/m²
Average land surface temperature is 22.1°C
The Factory area percentage and area estimated from satellite imagery are 3.2%, 13.9km²
The Commercial area percentage and area estimated from satellite imagery are 5.2%, 22.5km²
Distance to the nearest port is 264.2km
The Transportation area percentage and area estimated from satellite imagery are 19.0%, 82.1km²
The Power station area percentage and area estimated from satellite imagery are 4.2%, 18.3km²""", 6470.0),
    ("3 North_Hamgyong_Province rason_2020", """Full address of the given location is rason, North_Hamgyong_Province, PRK_4shot
Area of district of the given location is 147.2km²
Sum of nightlight intensity is 334.177
Average nightlight intensity is 0.352
Sum of NO₂ over the area is 0.011mol/m²
Sum of SO₂ over the area is 0.109mol/m²
Sum of CO over the area is 31.441mol/m²
Average land surface temperature is 8.2°C
The Factory area percentage and area estimated from satellite imagery are 0.9%, 1.3km²
The Commercial area percentage and area estimated from satellite imagery are 1.6%, 2.4km²
Distance to the nearest port is 155.9km
The Transportation area percentage and area estimated from satellite imagery are 9.1%, 13.3km²
The Power station area percentage and area estimated from satellite imagery are 1.9%, 2.8km²""", 359.0),
    ("4 North_Pyongan_Province shinuiju_2020", """Full address of the given location is shinuiju, North_Pyongan_Province, PRK_4shot
Area of district of the given location is 150.3km²
Sum of nightlight intensity is 2952.583
Average nightlight intensity is 4.17
Sum of NO₂ over the area is 0.006mol/m²
Sum of SO₂ over the area is 0.026mol/m²
Sum of CO over the area is 7.482mol/m²
Average land surface temperature is 14.4°C
The Factory area percentage and area estimated from satellite imagery are 1.3%, 2.0km²
The Commercial area percentage and area estimated from satellite imagery are 0.9%, 1.3km²
Distance to the nearest port is 198.0km
The Transportation area percentage and area estimated from satellite imagery are 9.1%, 13.7km²
The Power station area percentage and area estimated from satellite imagery are 1.7%, 2.5km²""", 1027.0),
]

# ---------------------------------------------------------
# Main loop: for each iteration, sample random few-shots from label_df_year
# ---------------------------------------------------------
COT_reasonings = pd.DataFrame(columns=["desc"])

results_dir = Path(f'test2/results')
results_dir.mkdir(parents=True, exist_ok=True)
cot_base_dir = Path(f"test2/COT_reasoning")
cot_base_dir.mkdir(parents=True, exist_ok=True)
plot_base_dir = Path(f'test2/results_plot')
plot_base_dir.mkdir(parents=True, exist_ok=True)
excel_base_dir = Path(f'test2/results_excel')
excel_base_dir.mkdir(parents=True, exist_ok=True)

for iteration in range(iter_num):
    COT_reasonings = pd.DataFrame(columns=["desc"])
    out_path = results_dir / f"{base_name}_iter_num_{iteration}.csv"
    print(results_dir)
    print(out_path)
    # if out_path.exists():
    #     print(f"[info] skip iteration {iteration}: {out_path} already exists")
    #     continue

    if fam == 'llama':
        FEWSHOT = FEWSHOT_LLAMA_2020
    elif model == 'gpt-5.1':
        FEWSHOT = FEWSHOT_GPT_51
    else:
        FEWSHOT = FEWSHOT_GPT_QWQ_2020

    fewshot_ids = [x[0] for x in FEWSHOT]

    # Build train_df from fixed 4 examples
    train_df = pd.DataFrame({
        "area_id": [x[0] for x in FEWSHOT],
        target_var: [x[2] for x in FEWSHOT],
    })
    
    for area, paragraph, _ in FEWSHOT:
        area = str(area)
        mask = (df['area_id'] == area)
        if mask.any():
            # 이미 있으면 desc만 덮어쓰기
            df.loc[mask, 'desc'] = paragraph
        else:
            # 없으면 새로 추가
            df = pd.concat([
                df,
                pd.DataFrame([{"area_id": area, "desc": paragraph}])
            ], ignore_index=True)

    X_train = train_df[['area_id']]
    y_train = train_df[[target_var]].rename(columns={target_var: col_var})

    X_test = df.loc[~df['area_id'].isin(fewshot_ids), ['area_id']].reset_index(drop=True) 
    y_test = pd.DataFrame({"area_id": X_test['area_id'], col_var: np.nan})   
    # X_test = test_df[['area_id']]
    # y_test = test_df[[target_var]].rename(columns={target_var: col_var})

    df_record = pd.DataFrame(X_test.copy())
    df_record['score'] = [-1 for _ in range(len(df_record))]
    df_record['ground_truth'] = y_test[col_var].to_numpy()
    for i in tqdm(range(len(X_test)), desc=f"iter {iteration}"):
        inference_prompt = get_prompt_for_inference_in_context(
            df, df_record, i, X_train, y_train, X_test, fewshot_target_question
        )
        # print(inference_prompt)
        # assert(0)
        model_output = query_gpt_openai(
            [inference_prompt], client, model=model, temperature=0.5,
            max_completion_tokens=25000, max_try_num=10
        )[0]
        model_output = model_output.replace(',', '')

        COT_reasonings.loc[i] = model_output
        cot_path = cot_base_dir / f"{base_name}_{iteration}.csv"
        COT_reasonings.to_csv(cot_path, index=False)

        try:
            cleaned = re.sub(r"(?<=\d)\s+(?=\d)", "", model_output)

            # number = 
            answer = float(re.findall(r"[-+]?\d*\.\d+|\d+", cleaned)[-1])
        except Exception:
            answer = -1

        df_record.loc[i, 'score'] = answer

    df_record.to_csv(out_path, index=False, header=True)
    print(f"[info] saved {out_path}")