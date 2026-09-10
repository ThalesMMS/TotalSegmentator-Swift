# Demonstração sintética — não é um modelo anatômico

`input.nii.gz` é um volume artificial 6×7×5, sem dados de pacientes.
`model/` contém apenas uma convolução 1×1×1 com dois canais: logits `[-x, x]`.
A máscara esperada é **intensidade > 0**, com 106 voxels de primeiro plano.
`expected.json` registra forma, affine e contagens. Não há pesos treinados do
TotalSegmentator, nem qualquer relação com eficácia em segmentação clínica.

Na raiz do pacote, execute `bash scripts/run_demo.sh`.
O script compila Swift, cria um diretório temporário novo e executa o pipeline
**sem Python**. Produz uma segmentação NIfTI com extensão de labels e um sidecar
de proveniência. O modelo/input não devem ser usados para segmentar pacientes.
