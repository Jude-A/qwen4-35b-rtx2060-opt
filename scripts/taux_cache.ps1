# Taux de succès du cache MoE (étape 2 du PLAN-20261207) : llama-completion se ferme proprement
# et journalise les compteurs du cache, ce que le serveur tué par les bancs ne fait pas.
param([string]$Out = (Join-Path $PSScriptRoot "..\results\taux-cache-$(Get-Date -Format yyyyMMddTHHmmss)"))
$rt = 'C:\Users\andre\Documents\Codex\2026-12-04\https-github-com-nbald-llama-cpp\llama-cuda'
$m = 'C:\Users\andre\Documents\ChatGPT\Qwen 35B\models\GSQ-RCO\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
New-Item -ItemType Directory -Force $Out | Out-Null
$profils = [ordered]@{
    'ancien' = @('-ot', 'blk\.(0|[2-9]|[1-2][0-9]|3[0-6])\.ffn_(gate|up|down)_exps=CPU', '--moe-cache-mib', '1024')
    'nouveau' = @('-ot', 'blk\.(0|[2-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps=CPU', '--moe-cache-mib', '2048')
}
$prompt = 'Explique en 6 paragraphes comment fonctionne un cache LRU et quand préférer LFU.'
foreach ($k in $profils.Keys) {
    $log = Join-Path $Out "$k.log"
    & "$rt\llama-completion.exe" -m $m --device CUDA0 --fit off -ngl 99 @($profils[$k]) --moe-cache-cpu-share 0.95 `
        -c 8192 -ctk q4_0 -ctv q4_0 -ub 1024 -t 12 -fa on --temp 0 -n 800 -no-cnv -v -p $prompt 2> $log | Out-Null
    "$k :"; Select-String -Path $log -Pattern 'hit rate|eval time' | ForEach-Object { '  ' + $_.Line.Trim() }
}
$Out
