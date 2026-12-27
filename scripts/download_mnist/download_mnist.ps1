param(
    [Parameter(Mandatory = $false, Position = 0)]
    [string]$TargetDir = "data/mnist"
)

$ErrorActionPreference = "Stop"

$BaseUrl = "https://ossci-datasets.s3.amazonaws.com/mnist"
$Files = @(
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte"
)

if (-not (Test-Path -Path $TargetDir)) {
    New-Item -ItemType Directory -Path $TargetDir | Out-Null
}

foreach ($File in $Files) {
    $Dest = Join-Path $TargetDir $File
    if (Test-Path -Path $Dest) {
        Write-Host "Already exists: $Dest"
        continue
    }

    $GzDest = "$Dest.gz"
    Write-Host "Downloading $File.gz..."
    Invoke-WebRequest -Uri "$BaseUrl/$File.gz" -OutFile $GzDest

    Write-Host "Extracting $File..."
    $InStream = [System.IO.File]::OpenRead($GzDest)
    try {
        $GzStream = New-Object System.IO.Compression.GZipStream($InStream, [System.IO.Compression.CompressionMode]::Decompress)
        try {
            $OutStream = [System.IO.File]::Create($Dest)
            try {
                $GzStream.CopyTo($OutStream)
            }
            finally {
                $OutStream.Dispose()
            }
        }
        finally {
            $GzStream.Dispose()
        }
    }
    finally {
        $InStream.Dispose()
    }

    Remove-Item -Path $GzDest -Force
}

Write-Host "Done! MNIST files are ready in $TargetDir."
