from mode_choice_lpmc import main

def test_main_prints_greeting(capsys):
    main()
    assert "mode-choice-lpmc" in capsys.readouterr().out
    
