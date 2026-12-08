param(
    [ValidateSet('4B','35B')][string]$Model = '4B',
    [ValidateSet('vulkan','cuda','cpu')][string]$Backend,
    [int]$Port = 8080,
    [ValidateSet('GSQ3','IQ2')][string]$Quant = 'GSQ3',
    # 2026-12-07 : plusieurs agents à la fois (débit total x2,1 à 4 séquences, results/batch-20261207T150747.txt du projet Qwen 35B)
    [int]$Parallel = 1,
    [int]$MoeCacheMib = 0,
    [int]$ContextSize = 0,   # (PowerShell ignore la casse : $Context se confondrait avec $context)
    [int]$UBatch = 0,
    [int]$ReasoningBudget = 2048,
    [switch]$Stock           # utiliser le binaire llama-cuda d'origine au lieu de downloads/opt-full
)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (!$Backend) {
    $Backend = if ($Model -eq '35B') { 'cuda' } else { 'vulkan' }
}
$folder = 'llama-vulkan'
$device = 'Vulkan0'
if ($Backend -eq 'cuda') {
    $optFolder = 'C:\Users\andre\Documents\ChatGPT\Qwen 35B\downloads\opt-full\llama-cuda'
    # 2026-12-07 (soir) : runtime opt-full = QSA sparse kv_rows en q4_0 + ggml-cpu GCC 13 -march=znver2 (IQ3_S/IQ2_XS sans STLF)
    $folder = if (!$Stock -and (Test-Path (Join-Path $optFolder 'llama-server.exe'))) { $optFolder } else { 'llama-cuda' }
    $device = 'CUDA0'
} elseif ($Backend -eq 'cpu') {
    $device = 'none'
}

$file = 'models/Qwen3.5-4B-Q4_K_M.gguf'
$placement = @('-ngl', '99', '--fit', 'off')
$context = '4096'
$modelOptions = @()
if ($Model -eq '35B') {
    $file = 'models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
    # 2026-12-07 (soir) : 131 072 (128K) par défaut en GSQ3 avec QSA sparse kv_rows (~418 Mio VRAM libres, ~303 j/s prefill)
    $context = if ($ContextSize -gt 0) { "$ContextSize" } elseif ($Backend -eq 'cuda' -and $Quant -eq 'GSQ3' -and !$Stock) { '131072' } else { '73728' }
    $ctxInt = [int]$context
    $placement = @('--fit', 'on', '-fitt', '512', '-fitc', $context)
    $modelOptions = @('-ctk', 'q8_0', '-ctv', 'q8_0', '-ub', '256',
        '--lazy-mode', 'on', '--cache-ram', '512', '--reasoning-budget', "$ReasoningBudget")
    if ($Backend -eq 'cuda') {
        $placement = @('--fit', 'off', '-ngl', '99', '-ncmoe', '36')
        # 2026-12-06 : quant retenu GSQ-RCO IQ3_XXS (divergence KL plus faible) ; -Quant IQ2 = ancien profil
        if ($Quant -eq 'GSQ3') {
            $file = 'C:\Users\andre\Documents\ChatGPT\Qwen 35B\models\GSQ-RCO\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
            # Couche 1 (IQ1_M) sur la RTX, couches 0 et 2-39 au CPU + cache MoE adaptatif en VRAM
            $placement = @('--fit', 'off', '-ngl', '99',
                '-ot', 'blk\.(0|[2-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps=CPU')
        }
        $ubVal = if ($UBatch -gt 0) { $UBatch } else { 1024 }
        # Sélection automatique du cache MoE selon la taille de contexte (voir RESULTATS-20261207-OPT.md)
        $cacheVal = if ($MoeCacheMib -gt 0) {
            $MoeCacheMib
        } elseif ($Quant -ne 'GSQ3') {
            1024
        } elseif ($ctxInt -le 73728) {
            2048
        } elseif ($ctxInt -le 131072) {
            1536
        } elseif ($ubVal -le 512) {
            896
        } else {
            640
        }
        $modelOptions = @('-ctk', 'q4_0', '-ctv', 'q4_0', '-ub', "$ubVal",
            '--lazy-mode', 'on', '--cache-ram', '512', '--reasoning-budget', "$ReasoningBudget",
            '--moe-cache-mib', "$cacheVal", '--moe-cache-cpu-share', '0.95',
            '--spec-type', 'ngram-mod')
    }
}
if ($Backend -eq 'cpu') {
    $placement = @('-ngl', '0', '--fit', 'off')
}

$exe = Join-Path $folder 'llama-server.exe'
if (!(Test-Path $file) -or !(Test-Path $exe)) {
    throw 'The model or llama.cpp backend is missing.'
}
if ($ContextSize -gt 0) { $context = "$ContextSize" }
$parallelOptions = @('-np', "$Parallel")
if ($Parallel -gt 1) { $parallelOptions += '-kvu' }
$threads = if ($Model -eq '35B' -and $Backend -eq 'cuda') { 12 } else { 8 }
& $exe -m $file --device $device @placement -c $context @modelOptions -t $threads -fa on @parallelOptions --sleep-idle-seconds 300 --host 127.0.0.1 --port $Port
exit $LASTEXITCODE
