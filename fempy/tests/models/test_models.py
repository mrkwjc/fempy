# -*- coding: utf-8 -*-
"""
Created on Tue Jun 28 11:17:22 2016

@author: mwojc
"""

if __name__ == '__main__':
    # Run tests from current file
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
