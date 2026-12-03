param([Parameter(Mandatory=$true)][string]$Directory)
$ErrorActionPreference='Stop'
$user=[System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
foreach ($sid in @($user,'S-1-5-18','S-1-5-32-544')) {
    & icacls.exe $Directory '/grant:r' ("*"+$sid+':(OI)(CI)F') | Out-Null
    if ($LASTEXITCODE) {throw 'Could not grant access to the private demo folder'}
}
& icacls.exe $Directory '/inheritance:r' | Out-Null
if ($LASTEXITCODE) {throw 'Could not restrict the private demo folder'}
