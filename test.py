import pandas as pd
from tqdm import tqdm
import argparse
from pathlib import Path

def prepare_historical_input(desc_path, label_path, output_path):
    print(f"[Info] Loading raw data...")
    # area_id가 숫자형으로 읽히면 앞의 0이 사라질 수 있으므로 dtype={'area_id': str} 필수
    df_desc = pd.read_csv(desc_path, dtype={'area_id': str})
    df_label = pd.read_csv(label_path, dtype={'area_id': str})

    print(f"[Info] Building 2018 Lookup Maps...")
    # 1. 2018년 데이터를 빠르게 찾기 위한 Dictionary 생성
    # Key: Region Code (예: 11110), Value: Description 또는 GRDP
    desc_18_map = {}
    label_18_map = {}

    # Label 데이터 매핑 (2018년 값)
    for _, row in df_label.iterrows():
        aid = str(row['area_id'])
        if aid.endswith('_2018'):
            region_code = aid.split('_')[0]  # '11110_2018' -> '11110'
            label_18_map[region_code] = row['GRDP']

    # Description 데이터 매핑 (2018년 텍스트)
    for _, row in df_desc.iterrows():
        aid = str(row['area_id'])
        if aid.endswith('_2018'):
            region_code = aid.split('_')[0]
            desc_18_map[region_code] = row['desc']

    print(f"[Info] Injecting 2018 Context into 2021 Data...")
    new_rows = []
    
    # 2021년 데이터만 필터링 (우리의 예측 타겟)
    # Label CSV 기준으로 순회합니다.
    targets_2021 = df_label[df_label['area_id'].str.endswith('_2021')]

    for _, row in tqdm(targets_2021.iterrows(), total=len(targets_2021), desc="Processing"):
        area_id_21 = str(row['area_id'])    # 예: 11110_2021
        region_code = area_id_21.split('_')[0] # 예: 11110
        gt_2021 = row['GRDP']               # 2021년 정답 (나중에 테스트용)

        # 2018년 데이터(설명+값)가 모두 존재하는 경우에만 처리
        if (region_code in desc_18_map) and (region_code in label_18_map):
            
            # 데이터 가져오기
            desc_18 = desc_18_map[region_code]
            val_18 = label_18_map[region_code]
            
            # 2021년 설명 가져오기
            try:
                desc_21 = df_desc[df_desc['area_id'] == area_id_21].iloc[0]['desc']
            except IndexError:
                # 2021년 설명이 없으면 스킵
                continue

            # ---------------------------------------------------------
            # [핵심] 텍스트 병합 (Prompt Injection)
            # ---------------------------------------------------------
            combined_desc = (
                f"[TARGET DATA: YEAR 2021]\n"
                f"{desc_21}\n\n"
                f"[REFERENCE DATA: YEAR 2018]\n"
                f"{desc_18}\n"
                f"RECORDED GRDP (2018): {val_18} Billion KRW\n\n"
            )
            
            new_rows.append({
                'area_id': area_id_21,  # 11110_2021 (메인 파이프라인에서 식별용)
                'desc': combined_desc,  # 합쳐진 텍스트
                'GRDP': gt_2021         # 2021년 정답
            })

    # DataFrame 생성 및 저장
    df_final = pd.DataFrame(new_rows)
    df_final.to_csv(output_path, index=False)
    
    print(f"\n[Success] Preprocessing Complete!")
    print(f" - Output Saved to: {output_path}")
    print(f" - Total Regions: {len(df_final)}")
    
    # 확인용 출력 (첫번째 데이터)
    print("\n[Sample Data Preview]")
    print(df_final.iloc[0]['desc'][:500] + "...\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='Path to Original Description CSV')
    parser.add_argument('--label_csv', required=True, help='Path to Original Label CSV')
    parser.add_argument('--output', required=True, help='Path to save the merged CSV')
    
    args = parser.parse_args()
    
    prepare_historical_input(args.csv, args.label_csv, args.output)