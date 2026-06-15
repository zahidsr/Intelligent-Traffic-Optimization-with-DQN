@echo off
:: Turkce karakter iceren kullanici adi icin P: surucu eslesmesi olustur
subst P: "%LOCALAPPDATA%\Programs\Python\Python313" 2>nul

:: Uygulama calistir
echo Uygulama baslatiliyor...
"P:\python.exe" "%~dp0main.py"

:: Surucu eslemesini kaldir (kapaninca)
subst P: /D 2>nul
